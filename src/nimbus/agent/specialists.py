from dataclasses import dataclass

from nimbus.agent.language import detect_language
from nimbus.agent.prompts import ACTIONS_SECTION, ALL_SECTIONS, POLICY_SECTION
from nimbus.router.intents import Intent


@dataclass(frozen=True)
class Specialist:
    name: str
    intents: frozenset[Intent]
    tools: frozenset[str] | None
    sections: tuple[str, ...]

    def allows(self, tool: str) -> bool:
        return self.tools is None or tool in self.tools


FULL = Specialist("full", frozenset(Intent), None, ALL_SECTIONS)

SPECIALISTS = {
    specialist.name: specialist
    for specialist in (
        Specialist(
            "transactions",
            frozenset({Intent.TRANSACTION_STATUS}),
            frozenset({"get_transaction", "escalate"}),
            (),
        ),
        Specialist(
            "actions",
            frozenset({Intent.DISPUTE, Intent.REFUND}),
            frozenset(
                {"get_transaction", "open_dispute", "request_refund", "search_policies", "escalate"}
            ),
            (POLICY_SECTION, ACTIONS_SECTION),
        ),
        Specialist(
            "policies",
            frozenset({Intent.POLICY_QUESTION}),
            frozenset({"search_policies", "get_transaction", "escalate"}),
            (POLICY_SECTION,),
        ),
        Specialist(
            "general",
            frozenset({Intent.HUMAN, Intent.SMALLTALK, Intent.OUT_OF_SCOPE}),
            frozenset({"escalate"}),
            (),
        ),
    )
}


def get_specialist(name: str) -> Specialist:
    return FULL if name == FULL.name else SPECIALISTS[name]


def specialist_for(intent: Intent) -> Specialist:
    return next(s for s in SPECIALISTS.values() if intent in s.intents)


def keeps_context(active: str | None, text: str) -> bool:
    return active not in (None, "general") and detect_language(text) is None


def next_specialist(active: str | None, intent: Intent) -> Specialist:
    chosen = specialist_for(intent)
    if chosen.name == "general" and active not in (None, "general"):
        return get_specialist(active)
    return chosen
