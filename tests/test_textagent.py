import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import textagent


class FakeProvider:
    name = "fake"

    def __init__(self, result_text="ok", raise_error=None):
        self.result_text = result_text
        self.raise_error = raise_error
        self.calls = []

    def generate(self, history, user_text, reasoning):
        self.calls.append(
            {"history": history, "user_text": user_text, "reasoning": reasoning}
        )
        if self.raise_error:
            raise self.raise_error
        return SimpleNamespace(text=self.result_text, usage={"input_tokens": 1}, model="fake-model")


def make_config(tmp_path, **overrides):
    defaults = dict(
        provider="openai",
        openai_api_key="key",
        anthropic_api_key=None,
        openai_model="gpt-normal",
        openai_reasoning_model="gpt-reason",
        anthropic_model="claude-test",
        request_timeout=5.0,
        max_output_tokens=32,
        history_file=tmp_path / "history.json",
        history_max_messages=2,
        reasoning_effort="low",
        default_reasoning_mode="1",
    )
    defaults.update(overrides)
    return textagent.AppConfig(**defaults)


def test_load_and_save_history_roundtrip(tmp_path):
    cfg = make_config(tmp_path)
    payload = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "system", "content": "skip"},
        {"role": "assistant", "content": 42},
    ]
    cfg.history_file.write_text(json.dumps(payload), encoding="utf-8")

    history = textagent.load_history(cfg)
    assert history == payload[:2]

    textagent.save_history(cfg, history)
    assert json.loads(cfg.history_file.read_text(encoding="utf-8")) == history


def test_load_history_removes_shell_command_turns(tmp_path):
    cfg = make_config(tmp_path)
    payload = [
        {"role": "user", "content": '& "d:\\project\\.venv\\Scripts\\Activate.ps1"'},
        {"role": "assistant", "content": "shell answer"},
        {"role": "user", "content": "normal"},
        {"role": "assistant", "content": "answer"},
    ]
    cfg.history_file.write_text(json.dumps(payload), encoding="utf-8")

    assert textagent.load_history(cfg) == payload[2:]


def test_load_history_missing_and_corrupt(tmp_path, caplog):
    cfg = make_config(tmp_path)
    assert textagent.load_history(cfg) == []

    cfg.history_file.write_text("{broken", encoding="utf-8")
    with caplog.at_level("WARNING"):
        assert textagent.load_history(cfg) == []
    assert "повреждён" in caplog.text


def test_history_for_request_slices():
    cfg = make_config(Path("."), history_max_messages=2)
    history = [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}, {"role": "user", "content": "3"}]
    assert textagent.history_for_request(cfg, history) == history[-2:]
    assert textagent.history_for_request(make_config(Path("."), history_max_messages=0), history) == []


def test_looks_like_shell_command():
    assert textagent.looks_like_shell_command('& "d:\\projects\\tool.ps1"')
    assert textagent.looks_like_shell_command("python script.py")
    assert textagent.looks_like_shell_command("D:\\temp\\run.exe")
    assert not textagent.looks_like_shell_command("Привет, как дела?")


def test_read_user_text_falls_back_to_input(monkeypatch):
    monkeypatch.setattr(textagent.os, "name", "posix", raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "hello")

    assert textagent.read_user_text("Вы: ") == "hello"


def test_read_user_text_preserves_empty_enter(monkeypatch):
    monkeypatch.setattr(textagent.os, "name", "posix", raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")

    assert textagent.read_user_text("Вы: ") == ""


def test_read_user_text_uses_windows_console_after_eof(monkeypatch):
    monkeypatch.setattr(textagent.os, "name", "nt", raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(EOFError()))
    monkeypatch.setattr(textagent, "read_windows_console_line", lambda prompt="": "hello")

    assert textagent.read_user_text("Вы: ") == "hello"


def test_read_windows_console_line_returns_none_when_no_console(monkeypatch):
    monkeypatch.setattr(textagent.os, "name", "nt", raising=False)
    monkeypatch.setattr("builtins.open", lambda *args, **kwargs: (_ for _ in ()).throw(OSError()))

    assert textagent.read_windows_console_line("Вы: ") is None


def test_print_usage_stats_and_history(capsys):
    textagent.print_usage_stats(SimpleNamespace(model="m", usage={}))
    textagent.print_usage_stats(
        SimpleNamespace(model="m", usage={"input_tokens": 1, "output_tokens_details": {"reasoning_tokens": 2}})
    )
    textagent.print_history([])
    textagent.print_history([{"role": "user", "content": "hi"}])

    out = capsys.readouterr().out
    assert "Статистика токенов недоступна" in out
    assert "reasoning_tokens=2" in out
    assert "История пуста" in out
    assert "Вы: hi" in out


def test_generate_response_success_and_error(tmp_path, capsys):
    cfg = make_config(tmp_path)
    provider = FakeProvider(result_text="answer")
    result = textagent.generate_response(provider, cfg, True, [{"role": "user", "content": "old"}], "new")
    assert result == "answer"
    assert provider.calls[0]["history"] == [{"role": "user", "content": "old"}]
    assert provider.calls[0]["reasoning"] is True

    error_provider = FakeProvider(raise_error=RuntimeError("boom"))
    error = textagent.generate_response(error_provider, cfg, False, [], "hi")
    assert "Ошибка fake" in error


def test_choose_reasoning_mode_and_main(monkeypatch, tmp_path):
    cfg = make_config(tmp_path, provider="anthropic")
    cfg2 = make_config(tmp_path, provider="anthropic", default_reasoning_mode="2")
    assert textagent.choose_reasoning_mode(cfg) is False
    assert textagent.choose_reasoning_mode(cfg2) is True

    prompts = iter(["hello", "exit"])
    monkeypatch.setattr(textagent, "load_config", lambda: cfg)
    monkeypatch.setattr(textagent, "create_provider", lambda loaded_cfg: FakeProvider())
    monkeypatch.setattr(textagent, "load_history", lambda loaded_cfg: [])
    monkeypatch.setattr(textagent, "choose_reasoning_mode", lambda loaded_cfg: False)
    monkeypatch.setattr(textagent, "save_history", lambda *args, **kwargs: None)
    monkeypatch.setattr(textagent, "print_history", lambda history: None)
    monkeypatch.setattr(textagent.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(textagent, "read_user_text", lambda prompt="": next(prompts))

    textagent.main()


def test_main_empty_input_does_not_exit(monkeypatch, tmp_path, capsys):
    cfg = make_config(tmp_path)
    prompts = iter(["", "exit"])
    monkeypatch.setattr(textagent, "load_config", lambda: cfg)
    monkeypatch.setattr(textagent, "create_provider", lambda loaded_cfg: FakeProvider())
    monkeypatch.setattr(textagent, "load_history", lambda loaded_cfg: [])
    monkeypatch.setattr(textagent, "choose_reasoning_mode", lambda loaded_cfg: False)
    monkeypatch.setattr(textagent.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(textagent, "read_user_text", lambda prompt="": next(prompts))

    textagent.main()

    out = capsys.readouterr().out
    assert "Введите непустое сообщение." in out
    assert "Работа завершена." in out


def test_main_handles_keyboard_interrupt(monkeypatch, tmp_path, capsys):
    cfg = make_config(tmp_path)
    monkeypatch.setattr(textagent, "load_config", lambda: cfg)
    monkeypatch.setattr(textagent, "create_provider", lambda loaded_cfg: FakeProvider())
    monkeypatch.setattr(textagent, "load_history", lambda loaded_cfg: [])
    monkeypatch.setattr(textagent, "choose_reasoning_mode", lambda loaded_cfg: False)
    monkeypatch.setattr(textagent.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(textagent, "read_user_text", lambda prompt="": (_ for _ in ()).throw(KeyboardInterrupt()))

    textagent.main()

    out = capsys.readouterr().out
    assert "Работа завершена." in out
    assert "История разговора" not in out


def test_choose_reasoning_mode_without_tty(monkeypatch, tmp_path):
    cfg = make_config(tmp_path)
    assert textagent.choose_reasoning_mode(cfg) is False
