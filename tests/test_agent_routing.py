import pytest

from nimbus.agent.graph import build_agent_graph, run_graph_turn
from nimbus.agent.llm import ScriptedLLM
from nimbus.agent.tools import McpTools
from nimbus.agent.types import LLMResponse, ToolCall
from nimbus.backend.seed import TX_DUPLICATE_B
from nimbus.router.intents import Intent
from nimbus.router.llm_router import RouterError, RouteResult

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skip(reason="specialists removed from graph."),
]

REFUND = LLMResponse(
    tool_calls=[
        ToolCall(
            id="c1",
            name="request_refund",
            arguments={"transaction_id": TX_DUPLICATE_B, "amount_minor": 10_000},
        )
    ]
)


def say(text):
    return LLMResponse(text=text)


class FakeRouter:
    def __init__(self, *intents, fail=False):
        self.intents = list(intents)
        self.fail = fail
        self.texts = []

    async def route(self, text):
        self.texts.append(text)
        if self.fail:
            raise RouterError("invalid route: 'x'")
        return RouteResult(self.intents.pop(0), 0, 0)


async def build(llm, client, router):
    return await build_agent_graph(
        llm=llm,
        tools=McpTools(client),
        system_prompt=lambda specialist: specialist.name,
        router=router,
    )


def specialist_of(llm, call):
    return llm.calls[call][0].content


def route_event(result):
    return next(event for event in result.trace if event["type"] == "route")


async def test_router_picks_specialist_and_tools(client):
    llm = ScriptedLLM([say("Fees are shown before you confirm")])
    graph = await build(llm, client, FakeRouter(Intent.POLICY_QUESTION))

    result = await run_graph_turn(graph, thread_id="t1", user_text="What are the fees?")

    assert specialist_of(llm, 0) == "policies"
    tools = {spec.name for spec in llm.tools_seen[0]}
    assert "search_policies" in tools
    assert "request_refund" not in tools
    event = route_event(result)
    assert (event["intent"], event["specialist"], event["kept"]) == (
        "policy_question",
        "policies",
        False,
    )


async def test_reply_without_words_keeps_specialist_without_routing(client):
    llm = ScriptedLLM([say("Which transaction?"), say("Looking")])
    router = FakeRouter(Intent.REFUND)
    graph = await build(llm, client, router)

    await run_graph_turn(graph, thread_id="t1", user_text="I want a refund")
    second = await run_graph_turn(graph, thread_id="t1", user_text=TX_DUPLICATE_B)

    assert router.texts == ["I want a refund"]
    assert specialist_of(llm, 1) == "actions"
    assert route_event(second)["kept"] is True


async def test_smalltalk_keeps_working_specialist(client):
    llm = ScriptedLLM([say("Which transaction?"), say("You're welcome")])
    graph = await build(llm, client, FakeRouter(Intent.REFUND, Intent.SMALLTALK))

    await run_graph_turn(graph, thread_id="t1", user_text="I want a refund")
    await run_graph_turn(graph, thread_id="t1", user_text="thanks for the help")

    assert specialist_of(llm, 1) == "actions"


async def test_new_request_switches_specialist(client):
    llm = ScriptedLLM([say("Which transaction?"), say("Fees are shown before you confirm")])
    graph = await build(llm, client, FakeRouter(Intent.REFUND, Intent.POLICY_QUESTION))

    await run_graph_turn(graph, thread_id="t1", user_text="I want a refund")
    await run_graph_turn(graph, thread_id="t1", user_text="What are the fees?")

    assert specialist_of(llm, 1) == "policies"


async def test_router_failure_back_to_full(client):
    llm = ScriptedLLM([say("Hello!")])
    graph = await build(llm, client, FakeRouter(fail=True))

    result = await run_graph_turn(graph, thread_id="t1", user_text="hello")

    assert specialist_of(llm, 0) == "full"
    assert "invalid route" in route_event(result)["error"]


async def test_resuming_confirmation_doesnt_route_again(client, session):
    llm = ScriptedLLM([REFUND, say("Done")])
    router = FakeRouter(Intent.REFUND)
    graph = await build(llm, client, router)

    first = await run_graph_turn(graph, thread_id="t1", user_text="Refund R$ 100 please")
    second = await run_graph_turn(graph, thread_id="t1", user_text="Yes confirmed")

    assert first.stop_reason == "needs_confirmation"
    assert second.stop_reason == "final_answer"
    assert router.texts == ["Refund R$ 100 please"]
    count = session.conn.execute("select count(*) from refund_requests").fetchone()[0]
    assert count == 1


async def test_specialist_cannot_use_tool_it_doesnt_have(client, session):
    llm = ScriptedLLM([REFUND, say("I can only look up transactions")])
    graph = await build(llm, client, FakeRouter(Intent.TRANSACTION_STATUS))

    result = await run_graph_turn(graph, thread_id="t1", user_text="Where is my money?")

    assert result.stop_reason == "final_answer"
    tool = next(event for event in result.trace if event["type"] == "tool_result")
    assert tool["is_error"] and "Unknown tool" in tool["content"]
    count = session.conn.execute("select count(*) from refund_requests").fetchone()[0]
    assert count == 0
