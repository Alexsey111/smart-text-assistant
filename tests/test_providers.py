from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

import providers


class FakeOpenAIClient:
    def __init__(self, *args, **kwargs):
        self.responses = SimpleNamespace(create=self._create)
        self.requests = []

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(
            output_text="openai answer",
            usage=SimpleNamespace(model_dump=lambda: {"input_tokens": 5, "output_tokens": 7}),
        )


class FakeAnthropicClient:
    def __init__(self, *args, **kwargs):
        self.messages = SimpleNamespace(create=self._create)
        self.requests = []

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="anthropic "),
                SimpleNamespace(type="text", text="answer"),
                SimpleNamespace(type="tool_use", text="ignored"),
            ],
            usage=SimpleNamespace(model_dump=lambda: {"input_tokens": 3}),
        )


def test_usage_to_dict_handles_known_shapes():
    payload = {"a": 1}
    assert providers._usage_to_dict(None) == {}
    assert providers._usage_to_dict(payload) == payload
    assert providers._usage_to_dict(SimpleNamespace(model_dump=lambda: {"b": 2})) == {"b": 2}
    assert providers._usage_to_dict(SimpleNamespace()) == {}


def test_openai_provider_generate_normal_and_reasoning(monkeypatch):
    fake_module = SimpleNamespace(OpenAI=FakeOpenAIClient)
    monkeypatch.setitem(sys.modules, "openai", fake_module)

    cfg = providers.AppConfig(
        provider="openai",
        openai_api_key="key",
        anthropic_api_key=None,
        openai_model="gpt-normal",
        openai_reasoning_model="gpt-reason",
        anthropic_model="claude",
        request_timeout=10.0,
        max_output_tokens=123,
        history_file=Path("history.json"),
        history_max_messages=8,
        reasoning_effort="low",
        default_reasoning_mode="1",
    )

    provider = providers.OpenAIProvider(cfg)
    normal = provider.generate([{"role": "assistant", "content": "hi"}], "hello", reasoning=False)
    reasoning = provider.generate([], "why", reasoning=True)

    assert normal.text == "openai answer"
    assert normal.model == "gpt-normal"
    assert normal.usage["input_tokens"] == 5
    assert reasoning.model == "gpt-reason"
    assert provider._client.responses.create.__self__.requests[0]["model"] == "gpt-normal"
    assert provider._client.responses.create.__self__.requests[1]["reasoning"] == {"effort": "low"}


def test_openai_provider_requires_key():
    cfg = providers.AppConfig(
        provider="openai",
        openai_api_key=None,
        anthropic_api_key=None,
        openai_model="gpt-normal",
        openai_reasoning_model="gpt-reason",
        anthropic_model="claude",
        request_timeout=10.0,
        max_output_tokens=123,
        history_file=__import__("pathlib").Path("history.json"),
        history_max_messages=8,
        reasoning_effort="low",
        default_reasoning_mode="1",
    )

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        providers.OpenAIProvider(cfg)


def test_anthropic_provider_generate_and_requires_key(monkeypatch):
    fake_module = SimpleNamespace(Anthropic=FakeAnthropicClient)
    monkeypatch.setitem(sys.modules, "anthropic", fake_module)

    cfg = providers.AppConfig(
        provider="anthropic",
        openai_api_key=None,
        anthropic_api_key="key",
        openai_model="gpt-normal",
        openai_reasoning_model="gpt-reason",
        anthropic_model="claude-test",
        request_timeout=9.0,
        max_output_tokens=77,
        history_file=Path("history.json"),
        history_max_messages=8,
        reasoning_effort="low",
        default_reasoning_mode="1",
    )

    provider = providers.AnthropicProvider(cfg)
    result = provider.generate([{"role": "assistant", "content": "hi"}], "hello", reasoning=True)

    assert result.text == "anthropic \nanswer"
    assert result.model == "claude-test"
    assert result.usage["input_tokens"] == 3
    assert provider._client.messages.create.__self__.requests[0]["max_tokens"] == 77
    assert "обдумайте решение" in provider._client.messages.create.__self__.requests[0]["system"]

    missing_cfg = providers.AppConfig(
        provider="anthropic",
        openai_api_key=None,
        anthropic_api_key=None,
        openai_model="gpt-normal",
        openai_reasoning_model="gpt-reason",
        anthropic_model="claude-test",
        request_timeout=9.0,
        max_output_tokens=77,
        history_file=Path("history.json"),
        history_max_messages=8,
        reasoning_effort="low",
        default_reasoning_mode="1",
    )

    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        providers.AnthropicProvider(missing_cfg)


def test_create_provider_unknown():
    cfg = providers.AppConfig(
        provider="unknown",
        openai_api_key="key",
        anthropic_api_key="key",
        openai_model="gpt-normal",
        openai_reasoning_model="gpt-reason",
        anthropic_model="claude-test",
        request_timeout=9.0,
        max_output_tokens=77,
        history_file=__import__("pathlib").Path("history.json"),
        history_max_messages=8,
        reasoning_effort="low",
        default_reasoning_mode="1",
    )

    with pytest.raises(ValueError, match="Неподдерживаемый провайдер"):
        providers.create_provider(cfg)
