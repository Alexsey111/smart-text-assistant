from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from config import AppConfig


SYSTEM_PROMPT = "Вы полезный ассистент, отвечайте на русском языке."


@dataclass(frozen=True)
class ProviderResult:
    text: str
    usage: dict[str, Any]
    model: str


class TextProvider(Protocol):
    name: str

    def generate(
        self,
        history: list[dict[str, str]],
        user_text: str,
        reasoning: bool,
    ) -> ProviderResult:
        ...


def _usage_to_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return usage
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return {}


class OpenAIProvider:
    name = "openai"

    def __init__(self, config: AppConfig) -> None:
        if not config.openai_api_key:
            raise RuntimeError("Не найден OPENAI_API_KEY. Добавьте ключ в .env или выберите другого провайдера.")

        from openai import OpenAI

        self._client = OpenAI(api_key=config.openai_api_key, timeout=config.request_timeout)
        self._normal_model = config.openai_model
        self._reasoning_model = config.openai_reasoning_model
        self._max_output_tokens = config.max_output_tokens
        self._reasoning_effort = config.reasoning_effort

    def generate(
        self,
        history: list[dict[str, str]],
        user_text: str,
        reasoning: bool,
    ) -> ProviderResult:
        model = self._reasoning_model if reasoning else self._normal_model
        input_messages = [*history, {"role": "user", "content": user_text}]
        request: dict[str, Any] = {
            "model": model,
            "instructions": SYSTEM_PROMPT,
            "input": input_messages,
            "max_output_tokens": self._max_output_tokens,
        }

        if reasoning:
            request["reasoning"] = {"effort": self._reasoning_effort}

        response = self._client.responses.create(**request)
        return ProviderResult(
            text=response.output_text or "",
            usage=_usage_to_dict(getattr(response, "usage", None)),
            model=model,
        )


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, config: AppConfig) -> None:
        if not config.anthropic_api_key:
            raise RuntimeError("Не найден ANTHROPIC_API_KEY. Добавьте ключ в .env или выберите OpenAI.")

        from anthropic import Anthropic

        self._client = Anthropic(api_key=config.anthropic_api_key, timeout=config.request_timeout)
        self._model = config.anthropic_model
        self._max_output_tokens = config.max_output_tokens

    def generate(
        self,
        history: list[dict[str, str]],
        user_text: str,
        reasoning: bool,
    ) -> ProviderResult:
        messages = [*history, {"role": "user", "content": user_text}]
        system_prompt = SYSTEM_PROMPT

        if reasoning:
            system_prompt += " Если задача сложная, сначала кратко обдумайте решение внутри ответа, затем дайте итог."

        response = self._client.messages.create(
            model=self._model,
            system=system_prompt,
            messages=messages,
            max_tokens=self._max_output_tokens,
        )
        text_parts = [
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text" and getattr(block, "text", None)
        ]

        return ProviderResult(
            text="\n".join(text_parts),
            usage=_usage_to_dict(getattr(response, "usage", None)),
            model=self._model,
        )


def create_provider(config: AppConfig) -> TextProvider:
    if config.provider == "openai":
        return OpenAIProvider(config)
    if config.provider == "anthropic":
        return AnthropicProvider(config)
    raise ValueError(f"Неподдерживаемый провайдер: {config.provider}")
