# Агент-планировщик путешествий

Учебный агент, который подбирает рейсы, отели и пакетные туры под состав группы, бюджет и предпочтения путешественников, и умеет перестраивать план при изменении вводных.


## Быстрый старт

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Собрать SQLite из CSV (один раз, после клонирования)
python scripts/csv_to_sql.py

# Прогнать тесты data/tools-слоя
pytest tests/ -v
```

После csv_to_sql.py появится data/travelers/travelers.sqlite, этот файл в гит не коммитится каждый собирает его локально.

## Запуск агента

В проекте есть LangGraph workflow по целевой архитектуре:

```text
classify_request -> plan_context -> RAG/tools -> generate_answer -> validate_answer
```

LangSmith и Langfuse подключены как optional observability-слой. Без ключей
локальный запуск, тесты и eval работают в deterministic fallback-режиме.

Запуск одного запроса:

```bash
python main.py "Подбери семейную поездку в Стамбул и не предлагай варианты без завтрака." --group-id G-0001
```

Полный JSON state для отладки:

```bash
python main.py "Что считается ночным прилётом и как вы это учитываете?" --json
```

Если `data/travelers/travelers.sqlite` ещё не собран, CLI и eval-скрипт создадут его из CSV автоматически.

### LLM-режим

По умолчанию workflow использует deterministic fallback-узлы, чтобы тесты и eval были воспроизводимыми. LLM-роли classifier/answer работают через `langchain-openai.ChatOpenAI`, поэтому можно использовать OpenAI, OpenRouter или любой OpenAI-compatible endpoint.

Обычный OpenAI:

```bash
export OPENAI_API_KEY=...
export TRAVEL_AGENT_CLASSIFIER_MODEL=gpt-4o-mini
export TRAVEL_AGENT_ANSWER_MODEL=gpt-4o-mini

python main.py "Подбери поездку в Стамбул" --group-id G-0001 --llm
```

OpenRouter:

```bash
export OPENROUTER_API_KEY=...
export TRAVEL_AGENT_LLM_BASE_URL=https://openrouter.ai/api/v1
export TRAVEL_AGENT_CLASSIFIER_MODEL=openai/gpt-4o-mini
export TRAVEL_AGENT_ANSWER_MODEL=openai/gpt-4o-mini

# optional headers for OpenRouter rankings/analytics
export OPENROUTER_HTTP_REFERER=https://example.com
export OPENROUTER_APP_TITLE=travel-agent

python main.py "Подбери поездку в Стамбул" --group-id G-0001 --llm
```

Произвольный OpenAI-compatible endpoint:

```bash
export TRAVEL_AGENT_LLM_API_KEY=...
export TRAVEL_AGENT_LLM_BASE_URL=http://localhost:8000/v1
export TRAVEL_AGENT_LLM_MODEL=my-chat-model

python main.py "Подбери поездку в Стамбул" --group-id G-0001 --llm
```

Приоритет ключей: `TRAVEL_AGENT_LLM_API_KEY`, затем `OPENROUTER_API_KEY`, затем `OPENAI_API_KEY`. Если задан `OPENROUTER_API_KEY` и base URL не задан, используется `https://openrouter.ai/api/v1`.

Если ключ не задан, `--llm` не ломает запуск: workflow остаётся в fallback-режиме.

## Observability: LangSmith и Langfuse

LangGraph получает `run_name`, `tags` и `metadata`, поэтому при включённом
LangSmith tracing в интерфейсе видны шаги workflow и входные параметры кейса.

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=...
export LANGSMITH_PROJECT=travel-agent
export TRAVEL_AGENT_LANGSMITH_DATASET=travel-agent-qa

python main.py "Подбери поездку в Стамбул" --group-id G-0001 --llm
```

Langfuse используется дополнительно для runtime-событий и score
`validation_ok`. Это не обязательная зависимость для запуска без ключей.

```bash
export LANGFUSE_PUBLIC_KEY=...
export LANGFUSE_SECRET_KEY=...
export LANGFUSE_HOST=https://cloud.langfuse.com

python main.py "Кто входит в группу G-0001?" --group-id G-0001
```

## LangSmith dataset

Dataset собирается только из `data/qa/qa.jsonl` и `data/reference/*.csv`.
Runtime агента эти файлы как источник ответа не читает.

Проверить payload без сетевых вызовов:

```bash
python scripts/create_langsmith_dataset.py --dry-run
```

Создать или дополнить dataset в LangSmith:

```bash
export LANGSMITH_API_KEY=...
python scripts/create_langsmith_dataset.py --dataset-name travel-agent-qa
```

Пересоздать примеры в существующем dataset:

```bash
python scripts/create_langsmith_dataset.py --dataset-name travel-agent-qa --recreate
```

## Первые замеры качества

`data/qa/` и `data/reference/` используются только внутри eval-скрипта. Runtime агента читает только:

- `data/documents/`
- `data/travelers/`

Запуск полного QA-прогона:

```bash
python scripts/run_eval.py
```

Eval с LLM-узлами:

```bash
python scripts/run_eval.py --llm
```

Запуск отдельной категории:

```bash
python scripts/run_eval.py --category planning
```

LangSmith experiment по заранее созданному dataset:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=...
python scripts/run_eval.py --langsmith --dataset-name travel-agent-qa
```

JSON-отчёт сохраняется в `eval_results/latest.json` и не коммитится. Основные метрики:

- `outcome_accuracy` — совпадение `outcome_type` с QA.
- `expected_entity_accuracy` — совпадение ожидаемых `flight_id`, `hotel_id`, `tour_id` из QA.
- `reference_flight_accuracy` / `reference_hotel_accuracy` — совпадение с `data/reference/*.csv`.
- `validation_ok_rate` — доля ответов без validator issues.

## Проверка перед сдачей

```bash
pytest tests -q
python scripts/run_eval.py --json --output /tmp/travel_agent_eval_latest.json
python scripts/create_langsmith_dataset.py --dry-run --preview-output /tmp/langsmith_dataset_preview.json
python main.py "Подбери семейную поездку в Стамбул и не предлагай варианты без завтрака." --group-id G-0001
```
