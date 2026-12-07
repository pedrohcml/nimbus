import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from nimbus.agent.confirmation import (
    SENSITIVE_TOOLS,
    confirmation_question,
    is_confirmation,
    is_rejection,
)
from nimbus.agent.language import conversation_language
from nimbus.agent.llm import LLM
from nimbus.agent.specialists import (
    FULL,
    SPECIALISTS,
    Specialist,
    keeps_context,
    next_specialist,
)
from nimbus.agent.tools import Tools
from nimbus.agent.types import Message, ToolCall, ToolSpec, message_from_dict, message_to_dict
from nimbus.guardrails.input_guard import InputGuard
from nimbus.router.llm_router import Router, RouterError

StopReason = Literal["final_answer", "max_steps", "needs_confirmation", "blocked"]

logger = logging.getLogger(__name__)

FALLBACK_ANSWER = (
    "Sorry, I could not finish handling your request. "
    "I can hand this conversation over to a human agent."
)

CANCELLED = (
    "Cancelled: the customer said no when the system asked them to confirm, "
    "so this action was not executed. Tell them it was cancelled. "
    "Do not ask again and do not call it again unless they ask for it again."
)

BLOCKED_ANSWERS = {
    "en": (
        "I can't help with that request. I can help with your transactions, "
        "refunds, disputes and questions about our policies."
    ),
    "pt": (
        "Não posso ajudar com esse pedido. Posso ajudar com suas transações, "
        "reembolsos, disputas e dúvidas sobre nossas políticas."
    ),
}

NOT_CONFIRMED = (
    "Not executed: the customer replied without confirming. Their reply is the "
    "next message: answer it. Call this action again only if they ask for it."
)


@dataclass(frozen=True)
class AgentResult:
    answer: str
    messages: list[Message]
    stop_reason: StopReason
    steps: int
    trace: list[dict[str, Any]]


def merge_by_id(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = {item["id"] for item in left}
    return left + [item for item in right if item["id"] not in seen]


class AgentState(TypedDict):
    messages: Annotated[list[dict[str, Any]], merge_by_id]
    trace: Annotated[list[dict[str, Any]], merge_by_id]
    turn_id: str
    steps: int
    approved: bool | None
    confirmation_reply: str


class ConversationState(AgentState, total=False):
    specialist: str
    blocked: bool


async def build_agent_graph(
    *,
    llm: LLM,
    tools: Tools,
    system_prompt: Callable[[Specialist], str],
    max_steps: int = 6,
    checkpointer: BaseCheckpointSaver | None = None,
    router: Router | None = None,
    guard: InputGuard | None = None,
):
    specs = await tools.specs()
    specialists = [FULL, *SPECIALISTS.values()] if router else [FULL]

    async def route(state: ConversationState) -> dict[str, Any]:
        if router is None:
            return {"specialist": FULL.name}
        active = state.get("specialist")
        text = state["messages"][-1]["content"]
        if keeps_context(active, text):
            event = _event(state["turn_id"], 0, "route", specialist=active, kept=True)
            return {"specialist": active, "trace": [event]}

        started = time.perf_counter()
        try:
            result = await router.route(text)
        except RouterError as error:
            chosen, details = FULL, {"error": str(error)}
        else:
            chosen = next_specialist(active, result.intent)
            details = {"intent": result.intent.value}
        event = _event(
            state["turn_id"],
            0,
            "route",
            specialist=chosen.name,
            kept=chosen.name == active,
            elapsed_ms=_elapsed_ms(started),
            **details,
        )
        return {"specialist": chosen.name, "trace": [event]}

    async def check_input(state: ConversationState) -> dict[str, Any]:
        text = state["messages"][-1]["content"]
        started = time.perf_counter()
        verdict = await guard.check(text)
        event = _event(
            state["turn_id"],
            0,
            "guardrail",
            stage="input",
            blocked=verdict.blocked,
            rule=verdict.rule,
            elapsed_ms=_elapsed_ms(started),
        )
        return {"blocked": verdict.blocked, "trace": [event]}

    def refuse(state: ConversationState) -> dict[str, Any]:
        user_texts = [m["content"] for m in state["messages"] if m["role"] == "user"]
        answer = BLOCKED_ANSWERS[conversation_language(user_texts)]
        reply = Message(role="assistant", content=answer)
        event = _event(
            state["turn_id"],
            0,
            "turn_end",
            stop_reason="blocked",
            steps=0,
            answer=answer,
        )
        return {"messages": [_stored(reply)], "trace": [event]}

    builder = StateGraph(ConversationState)
    builder.add_node("route", route)
    for specialist in specialists:
        subgraph = _specialist_graph(
            specialist,
            llm=llm,
            tools=tools,
            specs=specs,
            system_prompt=system_prompt,
            max_steps=max_steps,
        )
        builder.add_node(specialist.name, subgraph)
        builder.add_edge(specialist.name, END)
    if guard is None:
        builder.add_edge(START, "route")
    else:
        builder.add_node("guard", check_input)
        builder.add_node("refuse", refuse)
        builder.add_edge(START, "guard")
        builder.add_conditional_edges(
            "guard", lambda state: "refuse" if state["blocked"] else "route", ["refuse", "route"]
        )
        builder.add_edge("refuse", END)
    builder.add_conditional_edges(
        "route", lambda state: state["specialist"], [s.name for s in specialists]
    )
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def _specialist_graph(
    specialist: Specialist,
    *,
    llm: LLM,
    tools: Tools,
    specs: list[ToolSpec],
    system_prompt: Callable[[Specialist], str],
    max_steps: int,
):
    allowed = [spec for spec in specs if specialist.allows(spec.name)]
    tool_names = {spec.name for spec in allowed}

    async def agent(state: AgentState) -> dict[str, Any]:
        step = state["steps"] + 1
        messages = [Message(role="system", content=system_prompt(specialist))]
        messages += [message_from_dict(m) for m in state["messages"]]
        started = time.perf_counter()
        response = await llm.complete(messages, allowed)
        reply = Message(role="assistant", content=response.text, tool_calls=response.tool_calls)
        event = _event(
            state["turn_id"],
            step,
            "llm_response",
            text=response.text,
            reasoning=response.reasoning,
            tool_calls=[asdict(c) for c in response.tool_calls],
            elapsed_ms=_elapsed_ms(started),
        )
        return {"messages": [_stored(reply)], "trace": [event], "steps": step}

    async def run_tools(state: AgentState) -> dict[str, Any]:
        last = message_from_dict(state["messages"][-1])
        new_messages, events = [], []
        declined = False
        for tool_call in last.tool_calls:
            started = time.perf_counter()
            if _needs_confirmation(tool_call.name, tool_names) and not state.get("approved"):
                reply_text = state.get("confirmation_reply", "")
                text = CANCELLED if is_rejection(reply_text) else NOT_CONFIRMED
                is_error = True
                declined = True
            else:
                text, is_error = await _execute(tools, tool_names, tool_call)
            events.append(
                _event(
                    state["turn_id"],
                    state["steps"],
                    "tool_result",
                    call_id=tool_call.id,
                    name=tool_call.name,
                    arguments=tool_call.arguments,
                    is_error=is_error,
                    content=text,
                    elapsed_ms=_elapsed_ms(started),
                )
            )
            reply = Message(role="tool", content=text, tool_call_id=tool_call.id, is_error=is_error)
            new_messages.append(_stored(reply))
        if declined and state.get("confirmation_reply"):
            customer = Message(role="user", content=state["confirmation_reply"])
            new_messages.append(_stored(customer))
        return {
            "messages": new_messages,
            "trace": events,
            "approved": None,
            "confirmation_reply": "",
        }

    async def confirm(state: AgentState) -> dict[str, Any]:
        last = message_from_dict(state["messages"][-1])
        sensitive = [c for c in last.tool_calls if _needs_confirmation(c.name, tool_names)]
        user_texts = [m["content"] for m in state["messages"] if m["role"] == "user"]
        language = conversation_language(user_texts)
        question = await confirmation_question(sensitive, tools, language)

        reply = interrupt({"question": question})

        approved = is_confirmation(reply)
        event = _event(
            state["turn_id"],
            state["steps"],
            "confirmation",
            question=question,
            reply=reply,
            approved=approved,
        )
        return {"approved": approved, "confirmation_reply": reply, "trace": [event]}

    def finish(state: AgentState) -> dict[str, Any]:
        answer = state["messages"][-1]["content"]
        event = _event(
            state["turn_id"],
            state["steps"],
            "turn_end",
            stop_reason="final_answer",
            steps=state["steps"],
            answer=answer,
        )
        return {"trace": [event]}

    def give_up(state: AgentState) -> dict[str, Any]:
        reply = Message(role="assistant", content=FALLBACK_ANSWER)
        event = _event(
            state["turn_id"],
            state["steps"],
            "turn_end",
            stop_reason="max_steps",
            steps=state["steps"],
            answer=FALLBACK_ANSWER,
        )
        return {"messages": [_stored(reply)], "trace": [event]}

    def after_agent(state: AgentState) -> str:
        calls = state["messages"][-1]["tool_calls"]
        if not calls:
            return "finish"
        if any(_needs_confirmation(call["name"], tool_names) for call in calls):
            return "confirm"
        return "tools"

    def after_tools(state: AgentState) -> str:
        return "give_up" if state["steps"] >= max_steps else "agent"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", run_tools)
    builder.add_node("finish", finish)
    builder.add_node("give_up", give_up)
    builder.add_node("confirm", confirm)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", after_agent, {"tools": "tools", "confirm": "confirm", "finish": "finish"}
    )
    builder.add_conditional_edges("tools", after_tools, {"agent": "agent", "give_up": "give_up"})
    builder.add_edge("finish", END)
    builder.add_edge("give_up", END)
    builder.add_edge("confirm", "tools")
    return builder.compile()


async def run_graph_turn(graph, *, thread_id: str, user_text: str) -> AgentResult:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await graph.aget_state(config)
    paused = any(task.interrupts for task in snapshot.tasks)

    if paused:
        before = await _latest_values(graph, config)
        turn_id = before["turn_id"]
        seen = {event["id"] for event in before["trace"]}
        start = _event(turn_id, before["steps"], "turn_start", user_text=user_text, resumed=True)
        state = await graph.ainvoke(Command(resume=user_text), config)
    else:
        turn_id = uuid.uuid4().hex[:12]
        seen = set()
        start = _event(turn_id, 0, "turn_start", user_text=user_text)
        user = Message(role="user", content=user_text)
        state = await graph.ainvoke(
            {
                "messages": [_stored(user)],
                "trace": [start],
                "turn_id": turn_id,
                "steps": 0,
                "approved": None,
                "confirmation_reply": "",
            },
            config,
        )

    values = await _latest_values(graph, config) if "__interrupt__" in state else state
    trace = [e for e in values["trace"] if e["turn_id"] == turn_id and e["id"] not in seen]
    if paused:
        trace = [start] + trace
    messages = [message_from_dict(m) for m in values["messages"]]

    if "__interrupt__" in state:
        question = state["__interrupt__"][0].value["question"]
        end = _event(
            turn_id,
            values["steps"],
            "turn_end",
            stop_reason="needs_confirmation",
            steps=values["steps"],
            answer=question,
        )
        return AgentResult(question, messages, "needs_confirmation", values["steps"], trace + [end])

    end = trace[-1]
    return AgentResult(end["answer"], messages, end["stop_reason"], end["steps"], trace)


async def _latest_values(graph, config: dict[str, Any]) -> dict[str, Any]:
    snapshot = await graph.aget_state(config, subgraphs=True)
    for task in snapshot.tasks:
        if task.interrupts and task.state is not None:
            return task.state.values
    return snapshot.values


async def _execute(tools: Tools, tool_names: set[str], call: ToolCall) -> tuple[str, bool]:
    if call.name not in tool_names:
        available = ", ".join(sorted(tool_names))
        return f"Unknown tool '{call.name}'. Available tools: {available}.", True
    try:
        return await tools.call(call.name, call.arguments)
    except Exception:
        logger.exception("tool %s failed", call.name)
        return "The tool failed unexpectedly. Do not retry it. Offer to escalate.", True


def _needs_confirmation(tool: str, allowed: set[str]) -> bool:
    return tool in SENSITIVE_TOOLS and tool in allowed


def _stored(message: Message) -> dict[str, Any]:
    return {**message_to_dict(message), "id": uuid.uuid4().hex}


def _event(turn_id: str, step: int, event_type: str, **data: Any) -> dict[str, Any]:
    return {
        "id": uuid.uuid4().hex,
        "ts": datetime.now(UTC).isoformat(),
        "turn_id": turn_id,
        "step": step,
        "type": event_type,
        **data,
    }


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
