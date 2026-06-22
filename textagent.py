import json
import logging
import os
import sys

from config import AppConfig, load_config
from providers import ProviderResult, TextProvider, create_provider


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def load_history(config: AppConfig) -> list[dict[str, str]]:
    if not config.history_file.exists():
        return []

    try:
        with config.history_file.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            history = [
                message
                for message in data
                if isinstance(message, dict)
                and message.get("role") in {"user", "assistant"}
                and isinstance(message.get("content"), str)
            ]
            return remove_shell_command_turns(history)

        return []
    except json.JSONDecodeError:
        logging.warning("Файл истории повреждён. Начинаем новую историю.")
        return []


def save_history(config: AppConfig, history: list[dict[str, str]]) -> None:
    with config.history_file.open("w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=2)


def history_for_request(config: AppConfig, history: list[dict[str, str]]) -> list[dict[str, str]]:
    if config.history_max_messages <= 0:
        return []
    return history[-config.history_max_messages :]


def looks_like_shell_command(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False

    lowered = stripped.lower()
    if lowered.startswith("& "):
        return any(token in lowered for token in (".ps1", ".exe", ".bat", ".cmd", ".sh"))

    command_starts = (
        "set-executionpolicy",
        "activate.ps1",
        "deactivate",
        "source ",
        ".\\",
        "./",
        "cd ",
        "dir ",
        "ls ",
        "python ",
        "pip ",
        "powershell ",
        "cmd ",
    )
    if any(lowered.startswith(prefix) for prefix in command_starts):
        return True

    return len(stripped) > 2 and stripped[1] == ":" and stripped[2] == "\\"


def remove_shell_command_turns(history: list[dict[str, str]]) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    skip_next_assistant = False

    for message in history:
        if skip_next_assistant and message["role"] == "assistant":
            skip_next_assistant = False
            continue

        skip_next_assistant = False
        if message["role"] == "user" and looks_like_shell_command(message["content"]):
            skip_next_assistant = True
            continue

        cleaned.append(message)

    return cleaned


def read_windows_console_line(prompt: str) -> str | None:
    """Read a line from the real Windows console device.

    This is a fallback for Cursor/VS Code launch modes where sys.stdin is
    already closed and input() raises EOFError immediately.
    """
    try:
        with open("CONOUT$", "w", encoding="utf-8", errors="ignore") as conout:
            conout.write(prompt)
            conout.flush()

        with open("CONIN$", "r", encoding="utf-8", errors="ignore") as conin:
            line = conin.readline()
    except OSError:
        return None

    if line == "":
        return None

    return line.strip()


def read_user_text(prompt: str) -> str | None:
    """Read one user message from the console.

    First we use normal input(). If Cursor/VS Code starts Python with closed
    stdin, input() can raise EOFError immediately. On Windows we then retry via
    CONIN$/CONOUT$, which reads from the real console device.
    """
    try:
        return input(prompt).strip()
    except (EOFError, OSError):
        if os.name == "nt":
            return read_windows_console_line(prompt)
        raise

def print_usage_stats(result: ProviderResult) -> None:
    print("\n--- Usage ---")
    print(f"Provider model: {result.model}")

    if not result.usage:
        print("Статистика токенов недоступна.")
        print("-------------\n")
        return

    for key, value in result.usage.items():
        if isinstance(value, dict):
            nested = ", ".join(f"{nested_key}={nested_value}" for nested_key, nested_value in value.items())
            print(f"{key}: {nested}")
        else:
            print(f"{key}: {value}")

    print("-------------\n")


def generate_response(
    provider: TextProvider,
    config: AppConfig,
    reasoning: bool,
    history: list[dict[str, str]],
    user_text: str,
) -> str:
    try:
        result = provider.generate(
            history=history_for_request(config, history),
            user_text=user_text,
            reasoning=reasoning,
        )
        print_usage_stats(result)
        return result.text
    except Exception as error:
        logging.exception("Ошибка при запросе к провайдеру %s", provider.name)
        return f"Ошибка {provider.name}: {error}"


def choose_reasoning_mode(config: AppConfig) -> bool:
    mode = config.default_reasoning_mode

    if mode == "2":
        return True

    if config.provider == "anthropic":
        print("Anthropic будет использовать тот же API, без extended thinking. Для экономии включён обычный режим.")

    return False


def print_history(history: list[dict[str, str]]) -> None:
    print("\n=== История разговора ===")

    if not history:
        print("История пуста.")
        return

    for message in history:
        role = "Вы" if message["role"] == "user" else "Ассистент"
        print(f"{role}: {message['content']}")


def main() -> None:
    try:
        config = load_config()
        provider = create_provider(config)

        logging.info("Запуск умного текстового помощника")
        logging.info("Провайдер: %s", provider.name)
        logging.info("История хранится в файле: %s", config.history_file)
        logging.info("Лимит ответа: %s токенов", config.max_output_tokens)
        logging.info("Сообщений истории в запросе: %s", config.history_max_messages)
        logging.info("Режим по умолчанию: %s", config.default_reasoning_mode)

        history = load_history(config)
        reasoning = choose_reasoning_mode(config)

        print("\nВведите сообщение. Для выхода напишите: exit\n")

        while True:
            try:
                user_text = read_user_text("Вы: ")
            except KeyboardInterrupt:
                print("\nСохраняю историю и завершаю работу.")
                save_history(config, history)
                print("\nРабота завершена.")
                break
            except EOFError:
                print("\nКонсоль вернула EOF. Запустите файл из обычного терминала PowerShell командой: python textagent.py")
                save_history(config, history)
                print("\nРабота завершена.")
                break

            if user_text is None:
                print("\nВвод недоступен. Сохраняю историю и завершаю работу.")
                save_history(config, history)
                print("\nРабота завершена.")
                break

            if user_text.lower() in {"exit", "quit", "выход"}:
                save_history(config, history)
                print_history(history)
                print("\nРабота завершена.")
                break

            if not user_text:
                print("Введите непустое сообщение.")
                continue

            if looks_like_shell_command(user_text):
                print("Похоже, это команда оболочки, а не сообщение. Я её пропустил.")
                continue

            answer = generate_response(provider, config, reasoning, history, user_text)

            print(f"\nАссистент: {answer}\n")

            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": answer})
            save_history(config, history)
    except (KeyboardInterrupt, EOFError):
        print("\nРабота завершена.")


if __name__ == "__main__":
    main()
