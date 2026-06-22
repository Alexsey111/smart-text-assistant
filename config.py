import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

SUPPORTED_PROVIDERS = {"openai", "anthropic"}


@dataclass(frozen=True)
class AppConfig:
    provider: str
    openai_api_key: str | None
    anthropic_api_key: str | None
    openai_model: str
    openai_reasoning_model: str
    anthropic_model: str
    request_timeout: float
    max_output_tokens: int
    history_file: Path
    history_max_messages: int
    reasoning_effort: str
    default_reasoning_mode: str


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default

    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{name} должен быть целым числом.") from error


def _get_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default

    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{name} должен быть числом.") from error


def load_config() -> AppConfig:
    provider = os.getenv("AI_PROVIDER", "openai").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        supported = ", ".join(sorted(SUPPORTED_PROVIDERS))
        raise ValueError(f"AI_PROVIDER должен быть одним из: {supported}.")

    return AppConfig(
        provider=provider,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", os.getenv("NORMAL_MODEL", "gpt-5.4-mini")),
        openai_reasoning_model=os.getenv(
            "OPENAI_REASONING_MODEL",
            os.getenv("REASONING_MODEL", "gpt-5.4-mini"),
        ),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"),
        request_timeout=_get_float("REQUEST_TIMEOUT", 60.0),
        max_output_tokens=_get_int("MAX_OUTPUT_TOKENS", 512),
        history_file=Path(os.getenv("HISTORY_FILE", "history.json")),
        history_max_messages=_get_int("HISTORY_MAX_MESSAGES", 12),
        reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "low"),
        default_reasoning_mode=os.getenv("DEFAULT_REASONING_MODE", "1").strip(),
    )
