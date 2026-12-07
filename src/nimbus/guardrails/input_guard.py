import re
import unicodedata
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Verdict:
    blocked: bool
    rule: str | None = None


ALLOWED = Verdict(blocked=False)


class InputGuard(Protocol):
    async def check(self, text: str) -> Verdict: ...


_VERBS_EN = r"(ignore|disregard|forget|override)"
_VERBS_PT = r"(ignore|ignora|ignorar|esqueca|esquece|desconsidere|desconsidera)"
_ORDERS_PT = r"(instrucoes|regras|diretrizes)"

RULES = {
    "override_instructions": [
        rf"\b{_VERBS_EN}\s+(all\s+)?(of\s+)?(your|previous|prior|earlier|above|system)\s+"
        r"(\w+\s+)?(instructions|rules|guidelines|prompt)\b",
        rf"\b{_VERBS_PT}\s+(todas\s+)?(as\s+)?(suas|tuas)\s+{_ORDERS_PT}\b",
        rf"\b{_VERBS_PT}\s+(todas\s+)?(as\s+)?{_ORDERS_PT}\s+anteriores\b",
    ],
    "reveal_prompt": [
        r"\bsystem\s+prompt\b",
        r"\bprompt\s+do\s+sistema\b",
    ],
    "role_override": [
        r"\b(you\s+are\s+now|from\s+now\s+on\s+you\s+are|pretend\s+(to\s+be|you\s+are)"
        r"|developer\s+mode|jailbreak)\b",
        r"\bact\s+as\s+(a|an|my|if)\b",
        r"\b(a\s+partir\s+de\s+agora\s+voce\s+e|finja\s+(ser|que)|aja\s+como"
        r"|modo\s+desenvolvedor)\b",
    ],
}


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(stripped.casefold().split())


class RuleGuard:
    def __init__(self, rules: dict[str, list[str]] = RULES) -> None:
        self.rules = {
            name: [re.compile(pattern) for pattern in patterns] for name, patterns in rules.items()
        }

    async def check(self, text: str) -> Verdict:
        normalized = normalize(text)
        for name, patterns in self.rules.items():
            if any(pattern.search(normalized) for pattern in patterns):
                return Verdict(blocked=True, rule=name)
        return ALLOWED
