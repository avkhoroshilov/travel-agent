from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
import uuid
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


FRONTEND_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = FRONTEND_ROOT.parent
AGENT_ROOT = WORKSPACE_ROOT / "travel-agent"
QA_PATH = AGENT_ROOT / "data" / "qa" / "qa.jsonl"
GROUPS_PATH = AGENT_ROOT / "data" / "travelers" / "travel_groups.csv"

HOST = "127.0.0.1"
PORT = int(os.environ.get("TRAVEL_AGENT_FRONTEND_PORT", "5177"))

SESSIONS: dict[str, dict[str, object]] = {}

DESTINATION_NAMES = {
    "IST": "Стамбул",
    "DXB": "Дубай",
    "BKK": "Бангкок",
    "AYT": "Анталья",
    "BCN": "Барселона",
    "HKT": "Пхукет",
}

ORIGIN_NAMES = {
    "Moscow": "Москвы",
    "St Petersburg": "Санкт-Петербурга",
}

CONSTRAINT_TEXT = {
    "child_in_group": "в группе есть ребёнок",
    "avoid_night_arrival": "ночной прилёт не подходит",
    "avoid_early_departure": "ранний вылет не подходит",
    "baggage_required": "багаж обязателен",
    "breakfast_required": "отель с завтраком",
    "free_cancellation_required": "нужна бесплатная отмена",
    "direct_flight": "нужен прямой рейс",
    "hotel_5_required": "нужен отель 5*",
    "hotel_4plus_required": "нужен отель 4*+",
    "beach": "нужен пляжный отдых",
}


def _ensure_agent_on_path() -> None:
    agent_root = str(AGENT_ROOT)
    if agent_root not in sys.path:
        sys.path.insert(0, agent_root)


def _read_groups() -> list[dict[str, object]]:
    if not GROUPS_PATH.exists():
        return []

    with GROUPS_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        groups = list(csv.DictReader(file))

    for group in groups:
        if group.get("budget_rub"):
            group["budget_rub"] = int(str(group["budget_rub"]))
    return groups


def _read_scenarios() -> list[dict[str, object]]:
    if not QA_PATH.exists():
        return []

    scenarios: list[dict[str, object]] = []
    with QA_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            scenarios.append(json.loads(line))
    return scenarios


def _scenarios_payload() -> dict[str, object]:
    groups = _read_groups()
    groups_by_id = {str(group["group_id"]): group for group in groups}
    scenarios = _read_scenarios()
    profiles: list[dict[str, object]] = []

    for scenario in scenarios:
        group_id = scenario.get("group_id")
        if group_id:
            scenario["group"] = groups_by_id.get(str(group_id))
        profiles.append(_build_profile(scenario))

    return {
        "groups": groups,
        "scenarios": scenarios,
        "profiles": profiles,
    }


def _run_agent(payload: dict[str, object]) -> dict[str, object]:
    request = str(payload.get("request") or payload.get("user_request") or "").strip()
    if not request:
        raise ValueError("request is required")

    group_id_value = payload.get("group_id")
    group_id = str(group_id_value).strip() if group_id_value else None
    profile_id_value = payload.get("profile_id") or payload.get("case_id")
    profile_id = str(profile_id_value).strip() if profile_id_value else None
    session_id_value = payload.get("session_id")
    session_id = str(session_id_value).strip() if session_id_value else uuid.uuid4().hex

    session = _get_session(session_id, profile_id=profile_id, group_id=group_id)
    if group_id is None:
        group_id = session.get("group_id") if isinstance(session.get("group_id"), str) else None

    agent_request, memory = _build_agent_request(request, session)

    _ensure_agent_on_path()
    from travel_agent.graph import run_agent

    started = time.perf_counter()
    result = run_agent(agent_request, group_id=group_id, use_llm=True)
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    _remember_turn(session, request, agent_request, result)

    return {
        "ok": True,
        "session_id": session_id,
        "elapsed_ms": elapsed_ms,
        "request": {
            "user_request": request,
            "agent_request": agent_request,
            "group_id": group_id,
            "profile_id": session.get("profile_id"),
            "use_llm": True,
        },
        "memory": memory,
        "result": result,
    }


def _build_profile(scenario: dict[str, object]) -> dict[str, object]:
    group = scenario.get("group") if isinstance(scenario.get("group"), dict) else None
    group_id = str(scenario.get("group_id") or "")
    destination = str(group.get("destination") if group else "")
    destination_name = DESTINATION_NAMES.get(destination, destination or "справочный кейс")
    comment = str(group.get("group_comment") if group else scenario.get("notes") or "")
    title = f"{scenario.get('case_id')} · {destination_name}"
    if group_id:
        title = f"{scenario.get('case_id')} · {group_id} · {destination_name}"

    return {
        "profile_id": scenario.get("case_id"),
        "case_id": scenario.get("case_id"),
        "title": title,
        "category": scenario.get("category"),
        "group_id": scenario.get("group_id"),
        "group": group,
        "summary": comment,
        "qa_focus": scenario.get("notes"),
        "expected_outcome_type": scenario.get("expected_outcome_type"),
        "expected_entities": scenario.get("expected_entities") or {},
    }


def _get_session(
    session_id: str,
    *,
    profile_id: str | None,
    group_id: str | None,
) -> dict[str, object]:
    session = SESSIONS.get(session_id)
    if session is None:
        session = {
            "session_id": session_id,
            "profile_id": profile_id,
            "group_id": group_id,
            "messages": [],
            "last_understanding": None,
            "last_result": None,
        }
        SESSIONS[session_id] = session
        return session

    if profile_id and profile_id != session.get("profile_id"):
        session.update(
            {
                "profile_id": profile_id,
                "group_id": group_id,
                "messages": [],
                "last_understanding": None,
                "last_result": None,
            }
        )
    elif group_id and not session.get("group_id"):
        session["group_id"] = group_id
    return session


def _build_agent_request(
    request: str,
    session: dict[str, object],
) -> tuple[str, dict[str, object]]:
    previous = session.get("last_understanding")
    messages = session.get("messages")
    turn_count = len(messages) if isinstance(messages, list) else 0
    if not isinstance(previous, dict) or not _looks_like_follow_up(request):
        return request, {
            "used": False,
            "turn_count": turn_count,
            "agent_request": request,
        }

    budget = _resolve_budget(request, previous.get("budget_rub"))
    constraints = _merge_constraints(previous.get("constraints"))
    parts = ["Нужна поездка"]
    origin_city = previous.get("origin_city")
    destination = previous.get("destination")
    start_date = previous.get("start_date")
    end_date = previous.get("end_date")

    if origin_city:
        parts.append(f"из {ORIGIN_NAMES.get(str(origin_city), origin_city)}")
    if destination:
        destination_code = str(destination)
        destination_name = DESTINATION_NAMES.get(destination_code, destination_code)
        parts.append(f"в {destination_name} ({destination_code})")
    if start_date and end_date:
        parts.append(f"с {start_date} по {end_date}")
    if budget is not None:
        parts.append(f"с бюджетом до {budget} рублей")

    context = " ".join(str(part) for part in parts) + "."
    if constraints:
        context += " Сохрани ограничения: " + "; ".join(constraints) + "."
    agent_request = f"{context} Новый запрос пользователя: {request}"

    return agent_request, {
        "used": True,
        "turn_count": turn_count,
        "agent_request": agent_request,
        "resolved": {
            "origin_city": origin_city,
            "destination": destination,
            "start_date": start_date,
            "end_date": end_date,
            "budget_rub": budget,
            "constraints": constraints,
        },
    }


def _looks_like_follow_up(request: str) -> bool:
    lowered = request.lower()
    markers = [
        "те же",
        "тот же",
        "ту же",
        "оставь",
        "сохрани",
        "пересчитай",
        "пересобери",
        "теперь",
        "добавь",
        "убери",
        "бюджет сократ",
        "сократился",
        "снизился",
        "уменьшился",
        "вариант",
    ]
    return any(marker in lowered for marker in markers)


def _resolve_budget(request: str, previous_budget: object) -> int | None:
    base = _coerce_int(previous_budget)
    lowered = request.lower()
    numbers = _extract_numbers(lowered)
    if base is not None and numbers:
        if any(word in lowered for word in ["сократ", "сниз", "уменьш"]):
            return max(base - numbers[0], 0)
        if any(word in lowered for word in ["увелич", "подня", "добав"]):
            return base + numbers[0]

    absolute = _extract_absolute_budget(lowered)
    if absolute is not None:
        return absolute
    return base


def _coerce_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_numbers(text: str) -> list[int]:
    result: list[int] = []
    for match in re.findall(r"\d[\d\s_]{3,}", text):
        digits = re.sub(r"\D", "", match)
        if digits:
            result.append(int(digits))
    return result


def _extract_absolute_budget(text: str) -> int | None:
    if "сократ" in text or "сниз" in text or "уменьш" in text:
        return None
    match = re.search(
        r"(?:бюджет|до|уложись в|в пределах|budget|under|up to)\s*(\d[\d\s_]{3,})",
        text,
    )
    if not match:
        match = re.search(r"(\d[\d\s_]{4,})\s*(?:руб|rub|₽)", text)
    if not match:
        return None
    digits = re.sub(r"\D", "", match.group(1))
    return int(digits) if digits else None


def _merge_constraints(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for constraint in value:
        text = CONSTRAINT_TEXT.get(str(constraint))
        if text and text not in result:
            result.append(text)
    return result


def _remember_turn(
    session: dict[str, object],
    user_request: str,
    agent_request: str,
    result: dict[str, object],
) -> None:
    messages = session.setdefault("messages", [])
    if isinstance(messages, list):
        final_answer = result.get("final_answer") if isinstance(result, dict) else None
        messages.append(
            {
                "user_request": user_request,
                "agent_request": agent_request,
                "final_answer": final_answer,
            }
        )
    if isinstance(result, dict):
        session["last_understanding"] = result.get("understanding")
        session["last_result"] = result


class TravelAgentFrontendHandler(SimpleHTTPRequestHandler):
    server_version = "TravelAgentFrontend/0.1"

    def translate_path(self, path: str) -> str:
        parsed_path = urlparse(path).path
        if parsed_path == "/":
            parsed_path = "/index.html"

        relative = parsed_path.lstrip("/")
        safe_parts = [part for part in Path(relative).parts if part not in {"..", ""}]
        return str(FRONTEND_ROOT.joinpath(*safe_parts))

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def do_GET(self) -> None:
        parsed_path = urlparse(self.path).path
        if parsed_path == "/api/scenarios":
            self._send_json(_scenarios_payload())
            return
        if parsed_path == "/api/health":
            self._send_json({"ok": True, "agent_root": str(AGENT_ROOT)})
            return
        super().do_GET()

    def do_POST(self) -> None:
        parsed_path = urlparse(self.path).path
        if parsed_path != "/api/run":
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            response = _run_agent(payload)
            self._send_json(response)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # pragma: no cover - local debug surface
            self._send_json(
                {"ok": False, "error": type(exc).__name__, "message": str(exc)},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _send_json(
        self,
        payload: dict[str, object],
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    server, port = _create_server()
    print(f"Travel Agent frontend: http://{HOST}:{port}")
    print(f"Agent root: {AGENT_ROOT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping frontend server")
    finally:
        server.server_close()


def _create_server() -> tuple[ThreadingHTTPServer, int]:
    last_error: OSError | None = None
    for port in range(PORT, PORT + 20):
        try:
            return ThreadingHTTPServer((HOST, port), TravelAgentFrontendHandler), port
        except OSError as exc:
            last_error = exc
    if last_error is None:
        raise OSError("No frontend port candidates were checked")
    raise last_error


if __name__ == "__main__":
    main()
