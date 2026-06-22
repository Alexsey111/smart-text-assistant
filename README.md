# Smart Text Agent

Консольный AI-помощник на Python с поддержкой OpenAI и Anthropic.

## Что умеет

- диалог в консоли;
- выбор провайдера через `.env`;
- экономный режим по умолчанию;
- сохранение истории в `history.json`;
- фильтрация случайно вставленных команд оболочки из истории;
- ограничение длины ответа через `MAX_OUTPUT_TOKENS`;
- ограничение размера истории через `HISTORY_MAX_MESSAGES`;
- вывод usage-статистики после ответа.

## Запуск

### В обычном терминале

```bash
python textagent.py
```

### Через батник

```bat
run_terminal.bat
```

Этот вариант удобен, если хочется сразу открыть проект в обычной консоли с активированным виртуальным окружением.

## Настройка

Создайте `.env` на основе `.env.example`.

### OpenAI

```env
AI_PROVIDER=openai
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-5.4-mini
OPENAI_REASONING_MODEL=gpt-5.4-mini
DEFAULT_REASONING_MODE=1
MAX_OUTPUT_TOKENS=512
HISTORY_MAX_MESSAGES=12
HISTORY_FILE=history.json
```

### Anthropic

```env
AI_PROVIDER=anthropic
ANTHROPIC_API_KEY=your_anthropic_api_key_here
ANTHROPIC_MODEL=claude-haiku-4-5
DEFAULT_REASONING_MODE=1
MAX_OUTPUT_TOKENS=512
HISTORY_MAX_MESSAGES=12
HISTORY_FILE=history.json
```

`DEFAULT_REASONING_MODE=1` оставляет экономный режим включённым по умолчанию. Если поставить `2`, приложение будет стартовать в reasoning-режиме.

## Установка

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

## Важное про запуск из IDE

Если среда запуска не даёт интерактивный `stdin`, приложение покажет сообщение о недоступности ввода и завершится. Для нормальной работы используй обычный терминал или `run_terminal.bat`.

## История

История диалога хранится в `history.json`, но случайные команды оболочки из неё автоматически вычищаются при загрузке. Это помогает не тащить в новый сеанс мусор из прошлых запусков.
