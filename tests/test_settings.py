import pytest

from nimbus.agent.settings import (
    agent_model,
    input_guard_enabled,
    ollama_base_url,
    reasoning_effort,
    router_model,
    router_reasoning_effort,
    sampling_options,
    specialists_enabled,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (
        "NIMBUS_AGENT_MODEL",
        "NIMBUS_REASONING_EFFORT",
        "NIMBUS_ROUTER_MODEL",
        "NIMBUS_ROUTER_REASONING_EFFORT",
        "NIMBUS_SEED",
        "OLLAMA_BASE_URL",
        "NIMBUS_SPECIALISTS",
        "NIMBUS_INPUT_GUARD",
    ):
        monkeypatch.delenv(name, raising=False)


def test_default_model_is_gemma():
    assert agent_model() == "gemma4:12b"


def test_explicit_model_wins(monkeypatch):
    monkeypatch.setenv("NIMBUS_AGENT_MODEL", "gemma4:26b")
    assert agent_model() == "gemma4:26b"


def test_blank_model_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("NIMBUS_AGENT_MODEL", "")
    assert agent_model() == "gemma4:12b"


def test_reasoning_effort_defaults_medium(monkeypatch):
    assert reasoning_effort() == "medium"
    monkeypatch.setenv("NIMBUS_REASONING_EFFORT", "none")
    assert reasoning_effort() == "none"


def test_ollama_runs_locally_by_default():
    assert ollama_base_url() == "http://localhost:11434/v1"


def test_seed_is_integer(monkeypatch):
    monkeypatch.setenv("NIMBUS_SEED", "7")
    seed = sampling_options()["seed"]
    assert seed == 7
    assert isinstance(seed, int)


def test_router_defaults_to_local_gemma_without_reasoning():
    assert router_model() == "gemma4:12b"
    assert router_reasoning_effort() == "none"


def test_router_settings_can_be_changed(monkeypatch):
    monkeypatch.setenv("NIMBUS_ROUTER_MODEL", "gemma4:26b")
    monkeypatch.setenv("NIMBUS_ROUTER_REASONING_EFFORT", "medium")
    assert router_model() == "gemma4:26b"
    assert router_reasoning_effort() == "medium"


def test_specialists_off_by_default():
    assert specialists_enabled() is False


@pytest.mark.parametrize("value", ["1", "true", "on", "yes", "TRUE"])
def test_specialists_can_be_activated(monkeypatch, value):
    monkeypatch.setenv("NIMBUS_SPECIALISTS", value)
    assert specialists_enabled() is True


def test_input_guard_by_default():
    assert input_guard_enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "off", "no", "OFF"])
def test_input_guard_can_be_turned_off(monkeypatch, value):
    monkeypatch.setenv("NIMBUS_INPUT_GUARD", value)
    assert input_guard_enabled() is False
