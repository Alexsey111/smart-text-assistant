from pathlib import Path

import pytest

import config


def test_load_config_defaults_and_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "key-openai")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    monkeypatch.setenv("OPENAI_REASONING_MODEL", "gpt-reason")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key-anthropic")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-test")
    monkeypatch.setenv("REQUEST_TIMEOUT", "12.5")
    monkeypatch.setenv("MAX_OUTPUT_TOKENS", "128")
    monkeypatch.setenv("HISTORY_FILE", str(tmp_path / "history.json"))
    monkeypatch.setenv("HISTORY_MAX_MESSAGES", "7")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "medium")

    result = config.load_config()

    assert result.provider == "openai"
    assert result.openai_api_key == "key-openai"
    assert result.openai_model == "gpt-test"
    assert result.openai_reasoning_model == "gpt-reason"
    assert result.anthropic_api_key == "key-anthropic"
    assert result.anthropic_model == "claude-test"
    assert result.request_timeout == 12.5
    assert result.max_output_tokens == 128
    assert result.history_file == Path(tmp_path / "history.json")
    assert result.history_max_messages == 7
    assert result.reasoning_effort == "medium"


def test_load_config_invalid_provider(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "bogus")

    with pytest.raises(ValueError, match="AI_PROVIDER должен быть одним из"):
        config.load_config()


def test_get_int_and_float_validation(monkeypatch):
    monkeypatch.setenv("BROKEN_INT", "nope")
    monkeypatch.setenv("BROKEN_FLOAT", "nope")

    with pytest.raises(ValueError, match="BROKEN_INT должен быть целым числом"):
        config._get_int("BROKEN_INT", 1)

    with pytest.raises(ValueError, match="BROKEN_FLOAT должен быть числом"):
        config._get_float("BROKEN_FLOAT", 1.0)
