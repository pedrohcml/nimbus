from datetime import UTC, datetime

import pytest

from nimbus.agent.prompts import build_system_prompt
from nimbus.agent.specialists import (
    FULL,
    SPECIALISTS,
    get_specialist,
    keeps_context,
    next_specialist,
    specialist_for,
)
from nimbus.router.intents import Intent

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


def test_every_intent_has_one_specialist():
    for intent in Intent:
        owners = [s.name for s in SPECIALISTS.values() if intent in s.intents]
    assert len(owners) == 1, (intent, owners)


def test_specialist_prompts_have_own_sections():
    policies = build_system_prompt(NOW, SPECIALISTS["policies"].sections)
    assert "Policy and FAQ questions:" in policies
    assert "Disputes and refunds:" not in policies

    general = build_system_prompt(NOW, SPECIALISTS["general"].sections)
    assert "Policy and FAQ questions:" not in general
    assert "Disputes and refunds:" not in general
    assert "Other rules:" in general


def test_specialist_gets_needed_tools():
    assert not SPECIALISTS["transactions"].allows("request_refund")
    assert not SPECIALISTS["policies"].allows("open_dispute")
    assert SPECIALISTS["actions"].allows("request_refund")
    assert all(specialist.allows("escalate") for specialist in SPECIALISTS.values())
    assert FULL.allows("any_tool")


def test_dispute_and_refund_share_specialist():
    assert specialist_for(Intent.DISPUTE) is specialist_for(Intent.REFUND)


@pytest.mark.parametrize("text", ["tx_51c7e0d4", "sim", "R$ 100", "yes"])
def test_reply_without_words_keeps_active_specialist(text):
    assert keeps_context("actions", text)


def test_new_request_is_routed():
    assert not keeps_context("actions", "what is the fee to withdraw bitcoin?")


def test_first_message_always_routed():
    assert not keeps_context(None, "tx_51c7e0d4")


def test_general_doesnt_hold_conversation():
    assert not keeps_context("general", "tx_51c7e0d4")


@pytest.mark.parametrize("intent", [Intent.SMALLTALK, Intent.HUMAN, Intent.OUT_OF_SCOPE])
def test_general_intents_keep_working_specialist(intent):
    assert next_specialist("actions", intent).name == "actions"


def test_new_working_intent_switches_specialist():
    assert next_specialist("actions", Intent.POLICY_QUESTION).name == "policies"


def test_without_active_specialist_route_decides():
    assert next_specialist(None, Intent.SMALLTALK).name == "general"
    assert next_specialist("general", Intent.HUMAN).name == "general"


def test_full_found_by_name():
    assert get_specialist("full") is FULL
