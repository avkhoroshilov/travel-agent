# Travel Agent Chat Frontend

Локальная фронтовая обертка для агента из соседней папки `travel-agent`.

## Запуск

```bash
cd travel-agent-frontend
python server.py
```

Откройте `http://127.0.0.1:5177`.

Если используете созданное conda-окружение из корня workspace:

```powershell
. C:\ProgramData\anaconda3\shell\condabin\conda-hook.ps1
conda activate C:\Users\Igor\travel-agent\.conda-travel-agent
cd C:\Users\Igor\travel-agent\travel-agent-frontend
python server.py
```

Если порт занят, сервер возьмет следующий свободный. Нужный порт можно задать явно:

```bash
$env:TRAVEL_AGENT_FRONTEND_PORT=5180
python server.py
```

Сервер отдает статичный UI и локальные API:

- `GET /api/scenarios` читает QA-профили из `../travel-agent/data/qa/qa.jsonl` и группы из CSV.
- `POST /api/run` вызывает `travel_agent.graph.run_agent(...)` с `use_llm=True`.

В UI выбирается QA-профиль с нужными синтетическими данными, но вопрос вводится вручную
в чате. Готовые QA-запросы не подставляются.

Память хранится в процессе `server.py` по `session_id`: сервер запоминает последний
структурированный контекст агента и обогащает follow-up запросы вроде
`Оставь те же даты и направление, но бюджет сократился на 20000 рублей.`

Если LLM-ключи не заданы, существующий агент сам откатится на deterministic fallback.
