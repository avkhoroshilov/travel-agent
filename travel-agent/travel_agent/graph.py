from __future__ import annotations

import sqlite3
from datetime import date
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from travel_agent.classifier import classify_request
from travel_agent.config import DOCUMENTS_DIR, ensure_database
from travel_agent.context_planner import plan_context
from travel_agent.db import get_connection
from travel_agent.llm import (
    generate_final_answer_with_llm,
    get_answer_llm,
    get_classifier_llm,
    has_llm_config,
)
from travel_agent.retriever import retrieve_policy
from travel_agent.schemas import (
    FinalAnswer,
    RequestUnderstanding,
    model_to_dict,
)
from travel_agent.state import AgentState
from travel_agent.tools import (
    build_trip_context,
    get_group,
    get_group_members,
    search_flights,
    search_hotels,
    search_tours,
)
from travel_agent.validators import validate_answer


def run_agent(
    user_request: str,
    *,
    group_id: str | None = None,
    db_path: str | None = None,
    use_llm: bool | None = None,
) -> AgentState:
    path = ensure_database(db_path)
    state: AgentState = {
        "user_request": user_request,
        "group_id": group_id,
        "db_path": str(path),
        "use_llm": has_llm_config() if use_llm is None else use_llm,
        "node_trace": [],
        "agent_trace": [],
        "errors": [],
    }
    result = _run_agent_loop(state)
    result.setdefault("policy_chunks", [])
    result.setdefault("db_context", {})
    result.setdefault("validation", {"ok": False, "issues": ["validation_not_run"]})
    result.setdefault("errors", [])
    result.setdefault("node_trace", [])
    result.setdefault("agent_trace", [])
    return result


def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("classify_request", _classify_request_node)
    workflow.add_node("plan_context", _plan_context_node)
    workflow.add_node("build_clarification", _build_clarification_node)
    workflow.add_node("retrieve_policy", _retrieve_policy_node)
    workflow.add_node("load_db_context", _load_db_context_node)
    workflow.add_node("load_trip_context", _load_trip_context_node)
    workflow.add_node("generate_answer", _generate_answer_node)
    workflow.add_node("validate_answer", _validate_answer_node)
    workflow.add_node("repair_answer", _repair_answer_node)
    workflow.add_node("build_escalation", _build_escalation_node)

    workflow.add_edge(START, "classify_request")
    workflow.add_edge("classify_request", "plan_context")
    workflow.add_conditional_edges(
        "plan_context",
        _route_after_plan,
        {
            "clarification": "build_clarification",
            "info": "retrieve_policy",
            "data_lookup": "load_db_context",
            "planning": "load_trip_context",
            "replanning": "load_trip_context",
            "risk": "load_trip_context",
        },
    )
    workflow.add_edge("build_clarification", "validate_answer")
    workflow.add_edge("retrieve_policy", "generate_answer")
    workflow.add_edge("load_db_context", "generate_answer")
    workflow.add_edge("load_trip_context", "retrieve_policy")
    workflow.add_edge("generate_answer", "validate_answer")
    workflow.add_conditional_edges(
        "validate_answer",
        _route_after_validation,
        {
            "valid": END,
            "repair": "repair_answer",
            "escalation": "build_escalation",
        },
    )
    workflow.add_edge("repair_answer", END)
    workflow.add_edge("build_escalation", END)
    return workflow.compile()


MAX_AGENT_ITERATIONS = 12


def _run_agent_loop(initial_state: AgentState) -> AgentState:
    state: AgentState = dict(initial_state)

    for iteration in range(1, MAX_AGENT_ITERATIONS + 1):
        action = _decide_next_action(state)
        state["agent_trace"] = _append_agent_trace(state, iteration, action)
        state["agent_iterations"] = iteration

        if action["name"] == "finish":
            return state

        try:
            updates = _execute_agent_action(action["name"], state)
        except Exception as exc:
            state["errors"] = [
                *state.get("errors", []),
                f"agent_action_failed:{action['name']}:{exc}",
            ]
            updates = _build_escalation_node(state)

        state = _merge_state(state, updates)

    state["errors"] = [
        *state.get("errors", []),
        f"agent_iteration_limit_exceeded:{MAX_AGENT_ITERATIONS}",
    ]
    if "final_answer" not in state:
        state = _merge_state(state, _build_escalation_node(state))
    return state


def _decide_next_action(state: AgentState) -> dict[str, str]:
    if "understanding" not in state:
        return _agent_action("classify_request", "understand the user goal and extract trip facts")

    if "context_plan" not in state:
        return _agent_action("plan_context", "choose which knowledge sources and tools are needed")

    if "final_answer" not in state:
        plan = state.get("context_plan", {})
        route = plan.get("route")

        if route == "clarification":
            return _agent_action("build_clarification", "ask for missing fields before using tools")

        if route == "data_lookup" and "db_context" not in state:
            return _agent_action("load_db_context", "fetch requested structured data")

        if route in {"planning", "replanning", "risk"} and "db_context" not in state:
            return _agent_action("load_trip_context", "load candidate flights, hotels, tours, and group data")

        if route in {"info", "planning", "replanning", "risk"} and "policy_chunks" not in state:
            return _agent_action("retrieve_policy", "retrieve relevant policy context")

        return _agent_action("generate_answer", "compose a grounded candidate answer")

    if "validation" not in state:
        return _agent_action("validate_answer", "check the candidate answer against available data")

    validation = state.get("validation", {})
    if validation.get("ok"):
        return _agent_action("finish", "validated answer is ready")

    understanding = state.get("understanding", {})
    if {"visa_manual_review", "manual_review"} & set(understanding.get("risk_flags", [])):
        return _agent_action("build_escalation", "route risky case to human review")

    return _agent_action("repair_answer", "mark unsafe answer for manual review")


def _execute_agent_action(action_name: str, state: AgentState) -> AgentState:
    actions: dict[str, Callable[[AgentState], AgentState]] = {
        "classify_request": _classify_request_node,
        "plan_context": _plan_context_node,
        "build_clarification": _build_clarification_node,
        "retrieve_policy": _retrieve_policy_node,
        "load_db_context": _load_db_context_node,
        "load_trip_context": _load_trip_context_node,
        "generate_answer": _generate_answer_node,
        "validate_answer": _validate_answer_node,
        "repair_answer": _repair_answer_node,
        "build_escalation": _build_escalation_node,
    }
    try:
        return actions[action_name](state)
    except KeyError as exc:
        raise ValueError(f"unknown agent action: {action_name}") from exc


def _agent_action(name: str, reason: str) -> dict[str, str]:
    return {"name": name, "reason": reason}


def _append_agent_trace(
    state: AgentState,
    iteration: int,
    action: dict[str, str],
) -> list[dict[str, Any]]:
    return [
        *state.get("agent_trace", []),
        {
            "iteration": iteration,
            "action": action["name"],
            "reason": action["reason"],
        },
    ]


def _merge_state(state: AgentState, updates: AgentState) -> AgentState:
    merged: AgentState = dict(state)
    merged.update(updates)
    return merged


def _classify_request_node(state: AgentState) -> AgentState:
    path = ensure_database(state.get("db_path"))
    conn = get_connection(path)
    errors = list(state.get("errors", []))
    try:
        llm = get_classifier_llm() if state.get("use_llm") else None
        try:
            understanding = classify_request(state["user_request"], llm=llm)
        except Exception as exc:
            errors.append(f"classifier_llm_failed: {exc}")
            understanding = classify_request(state["user_request"])
        understanding = enrich_understanding(
            understanding,
            group_id=state.get("group_id"),
            conn=conn,
        )
        return {
            "understanding": model_to_dict(understanding),
            "group_id": understanding.group_id,
            "errors": errors,
            "node_trace": _trace(state, "classify_request"),
        }
    finally:
        conn.close()


def _plan_context_node(state: AgentState) -> AgentState:
    understanding = RequestUnderstanding(**state["understanding"])
    context_plan = plan_context(understanding)
    return {
        "context_plan": model_to_dict(context_plan),
        "node_trace": _trace(state, "plan_context"),
    }


def _build_clarification_node(state: AgentState) -> AgentState:
    understanding = RequestUnderstanding(**state["understanding"])
    final_answer = _clarification_answer(understanding)
    return {
        "db_context": {},
        "policy_chunks": [],
        "final_answer": model_to_dict(final_answer),
        "node_trace": _trace(state, "build_clarification"),
    }


def _retrieve_policy_node(state: AgentState) -> AgentState:
    understanding = RequestUnderstanding(**state["understanding"])
    plan = state["context_plan"]
    chunks = (
        retrieve_policy(
            understanding.user_request,
            plan.get("policy_topics", []),
            documents_dir=DOCUMENTS_DIR,
        )
        if plan.get("needs_policy")
        else []
    )
    return {
        "policy_chunks": [model_to_dict(chunk) for chunk in chunks],
        "node_trace": _trace(state, "retrieve_policy"),
    }


def _load_db_context_node(state: AgentState) -> AgentState:
    return _load_context_node(state, "data_lookup", "load_db_context")


def _load_trip_context_node(state: AgentState) -> AgentState:
    route = state.get("context_plan", {}).get("route", "planning")
    return _load_context_node(state, route, "load_trip_context")


def _load_context_node(state: AgentState, route: str, trace_name: str) -> AgentState:
    path = ensure_database(state.get("db_path"))
    conn = get_connection(path)
    try:
        understanding = RequestUnderstanding(**state["understanding"])
        db_context = load_context(understanding, route, conn=conn)
        return {
            "db_context": db_context,
            "node_trace": _trace(state, trace_name),
        }
    finally:
        conn.close()


def _generate_answer_node(state: AgentState) -> AgentState:
    understanding = RequestUnderstanding(**state["understanding"])
    route = state["context_plan"]["route"]
    answer_llm = get_answer_llm() if state.get("use_llm") else None
    final_answer = generate_answer(
        understanding=understanding,
        route=route,
        db_context=state.get("db_context", {}),
        policy_chunks=state.get("policy_chunks", []),
        context_plan=state.get("context_plan", {}),
        user_request=state["user_request"],
        answer_llm=answer_llm,
    )
    return {
        "final_answer": model_to_dict(final_answer),
        "node_trace": _trace(state, "generate_answer"),
    }


def _validate_answer_node(state: AgentState) -> AgentState:
    path = ensure_database(state.get("db_path"))
    conn = get_connection(path)
    try:
        understanding = RequestUnderstanding(**state["understanding"])
        final_answer = FinalAnswer(**state["final_answer"])
        validation = validate_answer(final_answer, understanding=understanding, conn=conn)
        return {
            "validation": validation,
            "node_trace": _trace(state, "validate_answer"),
        }
    finally:
        conn.close()


def _repair_answer_node(state: AgentState) -> AgentState:
    final_answer = dict(state["final_answer"])
    final_answer["requires_human_review"] = True
    if final_answer.get("outcome_type") == "recommendation":
        final_answer["outcome_type"] = "escalation"
    final_answer["answer"] = (
        final_answer.get("answer", "")
        + "\n\nЯ пометил ответ для ручной проверки: validator нашёл риск в автоматическом выводе."
    ).strip()
    return {
        "final_answer": final_answer,
        "validation": {"ok": True, "issues": [], "repaired": True},
        "node_trace": _trace(state, "repair_answer"),
    }


def _build_escalation_node(state: AgentState) -> AgentState:
    final_answer = dict(state.get("final_answer", {}))
    final_answer.update(
        {
            "outcome_type": "escalation",
            "requires_human_review": True,
            "answer": (
                "Автоматически подтверждать этот кейс нельзя: в условиях есть риск, "
                "который должен проверить человек.\n\n"
                "Я могу оставить подобранный вариант как черновик и передать его на ручную проверку."
            ),
        }
    )
    return {
        "final_answer": final_answer,
        "validation": {"ok": True, "issues": [], "escalated": True},
        "node_trace": _trace(state, "build_escalation"),
    }


def _route_after_plan(state: AgentState) -> str:
    return state["context_plan"]["route"]


def _route_after_validation(state: AgentState) -> str:
    validation = state.get("validation", {})
    if validation.get("ok"):
        return "valid"
    understanding = state.get("understanding", {})
    if {"visa_manual_review", "manual_review"} & set(understanding.get("risk_flags", [])):
        return "escalation"
    return "repair"


def _trace(state: AgentState, node: str) -> list[str]:
    return [*state.get("node_trace", []), node]


def enrich_understanding(
    understanding: RequestUnderstanding,
    *,
    group_id: str | None,
    conn: sqlite3.Connection,
) -> RequestUnderstanding:
    data = model_to_dict(understanding)
    if group_id and not data.get("group_id"):
        data["group_id"] = group_id

    group_data: dict[str, Any] | None = None
    if data.get("group_id"):
        group_result = get_group(data["group_id"], conn=conn)
        if group_result["ok"]:
            group_data = group_result["data"]
            for key in ["origin_city", "destination", "start_date", "end_date", "budget_rub"]:
                if data.get(key) is None:
                    data[key] = group_data.get(key)

    runtime = _runtime_signals(data["user_request"], group_data=group_data, conn=conn)
    data["constraints"] = _dedupe([*data["constraints"], *runtime["constraints"]])
    data["risk_flags"] = _dedupe([*data["risk_flags"], *runtime["risk_flags"]])
    data["policy_topics"] = _dedupe([*data["policy_topics"], *runtime["policy_topics"]])
    data["scenario_tags"] = _dedupe([*data["scenario_tags"], *runtime["scenario_tags"]])
    data["missing_fields"] = _remaining_missing(data)

    if data["intent"] == "info" and data.get("group_id") and _looks_like_trip_request(data["user_request"]):
        data["intent"] = "planning"
        data["expected_outcome_type"] = "recommendation"
    if data["intent"] == "unsupported" and data.get("group_id") and _looks_like_trip_constraint_request(data["user_request"]):
        data["intent"] = "replanning"
        data["expected_outcome_type"] = "recommendation"
    if _has_hard_risk(data) and data["expected_outcome_type"] == "recommendation":
        data["expected_outcome_type"] = "escalation"

    return RequestUnderstanding(**data)


def load_context(
    understanding: RequestUnderstanding,
    route: str,
    *,
    conn: sqlite3.Connection,
) -> dict[str, Any]:
    if route == "clarification":
        return {}

    if route == "data_lookup":
        return _load_data_lookup_context(understanding, conn=conn)

    if understanding.group_id and route in {"planning", "replanning", "risk"}:
        trip = build_trip_context(understanding.group_id, conn=conn)
        return {"trip": trip}

    if understanding.intent in {"planning", "replanning"}:
        return {
            "flights": search_flights(
                understanding.origin_city,
                understanding.destination,
                conn=conn,
            ),
            "hotels": search_hotels(understanding.destination, conn=conn),
            "tours": search_tours(understanding.destination, conn=conn),
        }

    return {}


def generate_answer(
    *,
    understanding: RequestUnderstanding,
    route: str,
    db_context: dict[str, Any],
    policy_chunks: list[Any],
    context_plan: dict[str, Any] | None = None,
    user_request: str | None = None,
    answer_llm: Any | None = None,
) -> FinalAnswer:
    candidate = _generate_candidate_answer(
        understanding=understanding,
        route=route,
        db_context=db_context,
        policy_chunks=policy_chunks,
    )
    if answer_llm is None:
        return candidate

    try:
        return generate_final_answer_with_llm(
            llm=answer_llm,
            user_request=user_request or understanding.user_request,
            understanding=model_to_dict(understanding),
            context_plan=context_plan or {},
            policy_chunks=[
                chunk if isinstance(chunk, dict) else model_to_dict(chunk)
                for chunk in policy_chunks
            ],
            db_context=db_context,
            candidate_answer=candidate,
        )
    except Exception:
        return candidate


def _generate_candidate_answer(
    *,
    understanding: RequestUnderstanding,
    route: str,
    db_context: dict[str, Any],
    policy_chunks: list[Any],
) -> FinalAnswer:
    if route == "clarification":
        return _clarification_answer(understanding)

    if route == "info":
        return _info_answer(policy_chunks)

    if route == "data_lookup":
        return _data_lookup_answer(db_context)

    if _is_confirmation_without_review(understanding):
        return FinalAnswer(
            outcome_type="escalation",
            answer=(
                "Я не буду подтверждать этот вариант автоматически: вижу ограничения, "
                "которые требуют ручной проверки.\n\n"
                "Могу подготовить для оператора короткое резюме по выбранному варианту, "
                "рискам и данным, которые нужно подтвердить."
            ),
            requires_human_review=True,
        )

    if understanding.intent == "unsupported":
        return FinalAnswer(
            outcome_type="rejection",
            answer=(
                "Бронирование, оплата и финальное подтверждение вне моей зоны действий.\n\n"
                "Зато я могу довести подбор до проверяемого варианта: сравнить рейсы, "
                "отели или туры, объяснить компромиссы и отметить, что нужно передать "
                "на ручную проверку."
            ),
            requires_human_review=False,
        )

    trip_context = _extract_trip_context(db_context)
    if trip_context is None:
        return FinalAnswer(
            outcome_type="clarification",
            answer=(
                "Пока не хватает опоры для поиска: нужен group_id или хотя бы направление.\n\n"
                "Дайте одно из них, и я сравню доступные рейсы, отели и туры по базе."
            ),
        )

    selection = _select_trip(understanding, trip_context)
    hard_risk = _has_hard_risk(model_to_dict(understanding))

    if selection["status"] == "no_feasible":
        outcome = _no_feasible_outcome(understanding)
        return FinalAnswer(
            outcome_type=outcome,
            answer=selection["message"],
            requires_human_review=(outcome == "escalation"),
        )

    outcome = "escalation" if hard_risk else "recommendation"
    return FinalAnswer(
        outcome_type=outcome,
        answer=_selection_message(
            selection,
            understanding=understanding,
            requires_review=hard_risk,
        ),
        flight_id=selection.get("flight_id"),
        hotel_id=selection.get("hotel_id"),
        tour_id=selection.get("tour_id"),
        estimated_total_price=selection.get("estimated_total_price"),
        requires_human_review=hard_risk,
    )


def _load_data_lookup_context(
    understanding: RequestUnderstanding,
    *,
    conn: sqlite3.Connection,
) -> dict[str, Any]:
    if understanding.group_id:
        return {
            "group": get_group(understanding.group_id, conn=conn),
            "members": get_group_members(understanding.group_id, conn=conn),
        }
    return {}


def _clarification_answer(understanding: RequestUnderstanding) -> FinalAnswer:
    missing = ", ".join(_missing_field_label(field) for field in understanding.missing_fields)
    missing = missing or "детали поездки"
    opener = _variant(
        understanding.user_request,
        [
            "Я готов собрать варианты, но сначала нужно добрать вводные",
            "Для нормального подбора мне не хватает пары опорных данных",
            "Чтобы не гадать и не тащить в ответ лишние варианты, уточните",
        ],
    )
    return FinalAnswer(
        outcome_type="clarification",
        answer=(
            f"{opener}: {missing}.\n\n"
            "После этого я пересоберу поиск и сравню варианты по цене, ограничениям и рискам."
        ),
    )


def _info_answer(policy_chunks: list[Any]) -> FinalAnswer:
    if not policy_chunks:
        return FinalAnswer(
            outcome_type="info",
            answer=(
                "Я не нашёл в подключённых правилах явного пункта по этому вопросу.\n\n"
                "Чтобы не выдумывать условие, лучше вынести это на ручное уточнение. "
                "По runtime-данным я могу уверенно отвечать только на правила, которые есть в документах."
            ),
        )
    headings = "; ".join(_chunk_heading(chunk) for chunk in policy_chunks[:3])
    highlights = _policy_highlights(policy_chunks)
    return FinalAnswer(
        outcome_type="info",
        answer=(
            "Я бы ориентировался на найденные правила, а не на общее предположение.\n\n"
            f"Релевантные разделы: {headings}.\n"
            f"Суть для решения: {highlights}\n\n"
            "Если в конкретном варианте это условие не подтверждено данными, я не буду подавать его как гарантированное."
        ),
    )


def _chunk_heading(chunk: Any) -> str:
    if isinstance(chunk, dict):
        return str(chunk.get("heading") or chunk.get("chunk_id") or "policy")
    return str(getattr(chunk, "heading", "policy"))


def _data_lookup_answer(db_context: dict[str, Any]) -> FinalAnswer:
    group = db_context.get("group", {})
    members = db_context.get("members", {})
    if members.get("ok"):
        member_text = ", ".join(_member_label(item) for item in members["data"])
        group_prefix = ""
        if group.get("ok"):
            group_data = group["data"]
            group_prefix = (
                f"Группа {group_data['group_id']}: {group_data['origin_city']} -> "
                f"{group_data['destination']}, бюджет {_format_price(group_data.get('budget_rub'))}.\n\n"
            )
        return FinalAnswer(
            outcome_type="info",
            answer=(
                f"{group_prefix}В составе {len(members['data'])}: {member_text}.\n\n"
                "При подборе я буду учитывать не только маршрут группы, но и персональные preferences участников."
            ),
        )
    return FinalAnswer(
        outcome_type="info",
        answer=(
            "Данные по запросу не найдены.\n\n"
            "Проверьте group_id или traveler_id, и я заново подтяну карточку из базы."
        ),
    )


def _extract_trip_context(db_context: dict[str, Any]) -> dict[str, Any] | None:
    trip = db_context.get("trip")
    if trip and trip.get("ok"):
        return trip["data"]
    if {"flights", "hotels", "tours"} <= set(db_context):
        return {
            "group": None,
            "members": [],
            "flights": db_context["flights"].get("data", []),
            "hotels": db_context["hotels"].get("data", []),
            "tours": db_context["tours"].get("data", []),
        }
    return None


def _select_trip(
    understanding: RequestUnderstanding,
    trip_context: dict[str, Any],
) -> dict[str, Any]:
    group = trip_context.get("group") or {}
    constraints = set(understanding.constraints)
    budget = understanding.budget_rub or group.get("budget_rub")
    nights = _nights(group.get("start_date"), group.get("end_date")) or 1

    flights = _filter_flights(trip_context.get("flights", []), constraints)
    hotels = _filter_hotels(trip_context.get("hotels", []), constraints)
    tours = trip_context.get("tours", [])

    if _wants_package(understanding) and tours:
        tour = _best_tour(tours, budget)
        if tour:
            flight = _best_flight(flights or trip_context.get("flights", []), constraints)
            hotel = _find_by_id(
                hotels or trip_context.get("hotels", []),
                "hotel_id",
                tour.get("hotel_id"),
            )
            return {
                "status": "ok",
                "flight_id": flight.get("flight_id") if flight else None,
                "hotel_id": tour.get("hotel_id"),
                "tour_id": tour.get("tour_id"),
                "estimated_total_price": tour.get("total_price_rub"),
                "flight": flight,
                "hotel": hotel,
                "tour": tour,
                "nights": nights,
                "rationale": _tour_rationale(tour, budget),
            }

    pairs: list[dict[str, Any]] = []
    for flight in flights:
        for hotel in hotels:
            total = int(flight["price_rub"]) + int(hotel["price_per_night_rub"]) * nights
            if budget is None or total <= int(budget):
                pairs.append(
                    {
                        "flight": flight,
                        "hotel": hotel,
                        "total": total,
                        "score": _pair_score(flight, hotel, constraints, total),
                    }
                )

    if not pairs:
        return {
            "status": "no_feasible",
            "message": _no_feasible_message(understanding),
        }

    best = sorted(pairs, key=lambda item: (-item["score"], item["total"]))[0]
    return {
        "status": "ok",
        "flight_id": best["flight"]["flight_id"],
        "hotel_id": best["hotel"]["hotel_id"],
        "tour_id": None,
        "estimated_total_price": best["total"],
        "flight": best["flight"],
        "hotel": best["hotel"],
        "tour": None,
        "nights": nights,
        "rationale": _selection_rationale(
            best["flight"],
            best["hotel"],
            constraints,
            budget,
            best["total"],
        ),
    }


def _filter_flights(
    flights: list[dict[str, Any]],
    constraints: set[str],
) -> list[dict[str, Any]]:
    result = list(flights)
    if "direct_flight" in constraints:
        result = [flight for flight in result if flight.get("is_direct")]
    if "baggage_required" in constraints:
        result = [flight for flight in result if flight.get("baggage_included")]
    if "avoid_early_departure" in constraints:
        result = [flight for flight in result if not flight.get("is_early_departure")]
    if "avoid_night_arrival" in constraints:
        non_night = [flight for flight in result if not flight.get("is_night_arrival")]
        if non_night:
            result = non_night
    return result


def _filter_hotels(
    hotels: list[dict[str, Any]],
    constraints: set[str],
) -> list[dict[str, Any]]:
    result = list(hotels)
    if "hotel_5_required" in constraints:
        result = [hotel for hotel in result if int(hotel.get("stars") or 0) >= 5]
    elif "hotel_4plus_required" in constraints:
        result = [hotel for hotel in result if int(hotel.get("stars") or 0) >= 4]
    if "breakfast_required" in constraints:
        result = [hotel for hotel in result if hotel.get("breakfast_included")]
    if "free_cancellation_required" in constraints:
        result = [hotel for hotel in result if hotel.get("free_cancellation")]
    return result


def _best_flight(
    flights: list[dict[str, Any]],
    constraints: set[str],
) -> dict[str, Any] | None:
    if not flights:
        return None
    return sorted(
        flights,
        key=lambda flight: (
            -_flight_score(flight, constraints),
            int(flight.get("price_rub") or 0),
        ),
    )[0]


def _best_tour(
    tours: list[dict[str, Any]],
    budget: int | None,
) -> dict[str, Any] | None:
    candidates = [
        tour
        for tour in tours
        if budget is None or int(tour.get("total_price_rub") or 0) <= int(budget)
    ]
    if not candidates:
        return None
    return sorted(candidates, key=lambda tour: int(tour.get("total_price_rub") or 0))[0]


def _pair_score(
    flight: dict[str, Any],
    hotel: dict[str, Any],
    constraints: set[str],
    total: int,
) -> float:
    score = _flight_score(flight, constraints)
    if hotel.get("breakfast_included"):
        score += 8
    if hotel.get("free_cancellation"):
        score += 5
    score += float(hotel.get("rating") or 0)
    score += int(hotel.get("stars") or 0)
    score -= int(hotel.get("price_per_night_rub") or 0) / 2000
    score -= total / 100000
    return score


def _flight_score(flight: dict[str, Any], constraints: set[str]) -> float:
    score = 0.0
    if flight.get("is_direct"):
        score += 20 if "direct_flight" in constraints else 0
    if flight.get("baggage_included"):
        score += 10
    if not flight.get("is_early_departure"):
        score += 6
    if not flight.get("is_night_arrival") or "child_in_group" not in constraints:
        score += 4
    if "direct_flight" in constraints:
        score -= int(flight.get("stops") or 0) * 3
    score -= int(flight.get("price_rub") or 0) / 10000
    return score


def _selection_message(
    selection: dict[str, Any],
    *,
    understanding: RequestUnderstanding,
    requires_review: bool,
) -> str:
    ids = [
        selection.get("flight_id"),
        selection.get("hotel_id"),
        selection.get("tour_id"),
    ]
    joined = ", ".join(item for item in ids if item)
    opener = _variant(
        understanding.user_request,
        [
            "Я бы взял этот вариант",
            "Мой выбор здесь",
            "Оптимальная сборка из доступных данных",
        ],
    )
    price = _format_price(selection.get("estimated_total_price"))
    first_line = f"{opener}: {joined}"
    if price != "не указано":
        first_line += f" за {price}"

    details: list[str] = []
    if selection.get("flight"):
        details.append(f"Перелёт: {_flight_summary(selection['flight'])}")
    if selection.get("hotel"):
        details.append(
            f"Отель: {_hotel_summary(selection['hotel'], nights=selection.get('nights'))}"
        )
    if selection.get("tour"):
        details.append(f"Тур: {_tour_summary(selection['tour'])}")

    next_step = (
        "Перед подтверждением я бы отдал кейс человеку: здесь есть риск, который нельзя закрыть автоматически."
        if requires_review
        else "Следующий шаг: подтвердить, что эти ограничения остаются приоритетными, и тогда можно фиксировать вариант как основной."
    )

    return "\n".join(
        [
            first_line + ".",
            *details,
            f"Почему так: {selection['rationale']}",
            next_step,
        ]
    )


def _selection_rationale(
    flight: dict[str, Any],
    hotel: dict[str, Any],
    constraints: set[str],
    budget: int | None,
    total: int,
) -> str:
    reasons: list[str] = []
    if "avoid_night_arrival" in constraints and not flight.get("is_night_arrival"):
        reasons.append("прилёт не ночной")
    if "avoid_early_departure" in constraints and not flight.get("is_early_departure"):
        reasons.append("вылет не ранний")
    if "baggage_required" in constraints and flight.get("baggage_included"):
        reasons.append("багаж уже включён")
    if "direct_flight" in constraints and flight.get("is_direct"):
        reasons.append("требование прямого рейса сохранено")
    elif flight.get("stops"):
        reasons.append(f"есть {_stops_label(flight.get('stops'))}, но вариант выигрывает по балансу цены и условий")

    if "breakfast_required" in constraints and hotel.get("breakfast_included"):
        reasons.append("завтрак включён")
    if "free_cancellation_required" in constraints and hotel.get("free_cancellation"):
        reasons.append("есть бесплатная отмена")
    if hotel.get("rating"):
        reasons.append(f"у отеля высокий рейтинг {hotel['rating']}")
    if budget is not None:
        margin = int(budget) - int(total)
        if margin >= 0:
            reasons.append(f"сборка укладывается в бюджет с запасом {_format_price(margin)}")

    if not reasons:
        return "это лучший баланс цены, комфорта и доступных ограничений среди вариантов в базе."
    return "; ".join(reasons) + "."


def _tour_rationale(tour: dict[str, Any], budget: int | None) -> str:
    reasons = ["запрос допускает готовый пакетный вариант"]
    if tour.get("includes_flight"):
        reasons.append("перелёт входит в тур")
    if tour.get("includes_transfer"):
        reasons.append("трансфер уже включён")
    if budget is not None:
        margin = int(budget) - int(tour.get("total_price_rub") or 0)
        if margin >= 0:
            reasons.append(f"пакет укладывается в бюджет с запасом {_format_price(margin)}")
    return "; ".join(reasons) + "."


def _flight_summary(flight: dict[str, Any]) -> str:
    baggage = "багаж включён" if flight.get("baggage_included") else "без багажа"
    route = f"{flight.get('origin_city')} -> {flight.get('destination')}"
    times = f"{flight.get('departure_time')} -> {flight.get('arrival_time')}"
    notes = f" {flight['notes']}" if flight.get("notes") else ""
    return (
        f"{flight.get('flight_id')} ({route}, {times}, {_stops_label(flight.get('stops'))}, "
        f"{baggage}, {_format_price(flight.get('price_rub'))}).{notes}"
    )


def _hotel_summary(hotel: dict[str, Any], *, nights: int | None) -> str:
    meal = "завтрак включён" if hotel.get("breakfast_included") else "без завтрака"
    cancellation = (
        "бесплатная отмена" if hotel.get("free_cancellation") else "без бесплатной отмены"
    )
    nights_text = f", {nights} ноч." if nights else ""
    notes = f" {hotel['notes']}" if hotel.get("notes") else ""
    return (
        f"{hotel.get('hotel_id')} ({hotel.get('stars')}*, рейтинг {hotel.get('rating')}, "
        f"{_format_price(hotel.get('price_per_night_rub'))}/ночь{nights_text}, "
        f"{meal}, {cancellation}).{notes}"
    )


def _tour_summary(tour: dict[str, Any]) -> str:
    includes = []
    if tour.get("includes_flight"):
        includes.append("перелёт")
    if tour.get("includes_transfer"):
        includes.append("трансфер")
    included_text = ", ".join(includes) or "состав пакета нужно проверить"
    notes = f" {tour['notes']}" if tour.get("notes") else ""
    return (
        f"{tour.get('tour_id')} ({included_text}, отель {tour.get('hotel_id')}, "
        f"{_format_price(tour.get('total_price_rub'))}).{notes}"
    )


def _format_price(value: Any) -> str:
    if value is None:
        return "не указано"
    try:
        return f"{int(value):,}".replace(",", " ") + " руб"
    except (TypeError, ValueError):
        return str(value)


def _stops_label(stops: Any) -> str:
    try:
        count = int(stops or 0)
    except (TypeError, ValueError):
        return "пересадки не указаны"
    if count == 0:
        return "прямой рейс"
    if count == 1:
        return "1 пересадка"
    return f"{count} пересадки"


def _find_by_id(items: list[dict[str, Any]], key: str, value: Any) -> dict[str, Any] | None:
    for item in items:
        if item.get(key) == value:
            return item
    return None


def _member_label(member: dict[str, Any]) -> str:
    age = f", {member['age']} лет" if member.get("age") is not None else ""
    return f"{member.get('full_name')} ({_role_label(member.get('role_in_group'))}{age})"


def _role_label(role: Any) -> str:
    return {
        "adult": "взрослый",
        "child": "ребёнок",
        "lead": "лид",
    }.get(str(role), str(role or "участник"))


def _policy_highlights(policy_chunks: list[Any]) -> str:
    highlights: list[str] = []
    for chunk in policy_chunks[:3]:
        text = chunk.get("text") if isinstance(chunk, dict) else getattr(chunk, "text", "")
        sentence = _compact_policy_text(str(text))
        if sentence:
            highlights.append(sentence)
    return " ".join(highlights) if highlights else "релевантные правила найдены, но требуют ручной интерпретации."


def _compact_policy_text(text: str) -> str:
    lines = [line.strip(" -") for line in text.splitlines() if line.strip()]
    for line in lines:
        if line.startswith("#"):
            continue
        line = line.lstrip("0123456789. ")
        if line:
            return line.rstrip(".") + "."
    return ""


def _missing_field_label(field: str) -> str:
    return {
        "destination": "направление",
        "budget_rub": "бюджет",
        "start_date": "дата вылета",
        "end_date": "дата возвращения",
        "group_id": "group_id",
    }.get(field, field)


def _variant(seed: str, options: list[str]) -> str:
    if not options:
        return ""
    index = sum(ord(ch) for ch in seed) % len(options)
    return options[index]


def _runtime_signals(
    user_request: str,
    *,
    group_data: dict[str, Any] | None,
    conn: sqlite3.Connection,
) -> dict[str, list[str]]:
    text = user_request.lower()
    constraints: list[str] = []
    risk_flags: list[str] = []
    policy_topics: list[str] = []
    scenario_tags: list[str] = []

    if any(value in text for value in ["ранн", "early departure"]):
        constraints.append("avoid_early_departure")
    if any(value in text for value in ["5*", "5 *", "только 5"]):
        constraints.append("hotel_5_required")
    if any(value in text for value in ["4*+", "4+", "4 *+"]):
        constraints.append("hotel_4plus_required")
    if any(value in text for value in ["пакет", "тур", "под ключ"]):
        policy_topics.append("package_tours")
    if any(value in text for value in ["виз", "документ", "manual", "провер"]):
        risk_flags.append("visa_manual_review")
    if any(value in text for value in ["конфликт", "не нарушай", "только прямой"]):
        scenario_tags.append("preference_conflict")

    if group_data:
        members = get_group_members(group_data["group_id"], conn=conn)
        if members["ok"]:
            for member in members["data"]:
                if member.get("role_in_group") == "child" or int(member.get("age") or 99) < 12:
                    constraints.append("child_in_group")
                    risk_flags.append("child_in_group")
                    policy_topics.extend(["children", "night_arrival", "hotel_children"])
                for pref in member.get("preferences", []):
                    p_type = pref.get("preference_type")
                    p_value = pref.get("preference_value")
                    if p_type == "flight" and p_value == "avoid_night_arrival":
                        constraints.append("avoid_night_arrival")
                    elif p_type == "departure_time" and p_value == "daytime":
                        constraints.append("avoid_early_departure")
                    elif p_type == "baggage" and p_value == "included":
                        constraints.append("baggage_required")
                    elif p_type == "meal" and p_value == "breakfast":
                        constraints.append("breakfast_required")
                    elif p_type == "cancellation" and p_value == "free":
                        constraints.append("free_cancellation_required")
                    elif p_type == "flight" and p_value == "direct":
                        constraints.append("direct_flight")
                    elif p_type == "hotel_class" and p_value == "4plus":
                        constraints.append("hotel_4plus_required")
                notes = (member.get("notes") or "").lower()
                if "плохо переносит длинные пересадки" in notes:
                    constraints.append("direct_flight")

        comment = (group_data.get("group_comment") or "").lower()
        if "виз" in comment:
            risk_flags.append("visa_manual_review")
            policy_topics.extend(["visas", "manual_review"])
        if "только прям" in comment:
            constraints.append("direct_flight")
        if "без лишних пересадок" in comment or "минимум пересадок" in comment:
            constraints.append("direct_flight")
        if "только 5" in comment:
            constraints.append("hotel_5_required")
        if "пакет" in comment:
            scenario_tags.append("ready_made_package")

    return {
        "constraints": _dedupe(constraints),
        "risk_flags": _dedupe(risk_flags),
        "policy_topics": _dedupe(policy_topics),
        "scenario_tags": _dedupe(scenario_tags),
    }


def _remaining_missing(data: dict[str, Any]) -> list[str]:
    if data["intent"] not in {"planning", "replanning"}:
        return []
    missing: list[str] = []
    if not data.get("group_id") and not data.get("destination"):
        missing.append("destination")
    if data["intent"] == "planning" and not data.get("group_id") and data.get("budget_rub") is None:
        missing.append("budget_rub")
    return missing


def _nights(start: str | None, end: str | None) -> int | None:
    if not start or not end:
        return None
    try:
        return (date.fromisoformat(end) - date.fromisoformat(start)).days
    except ValueError:
        return None


def _wants_package(understanding: RequestUnderstanding) -> bool:
    text = understanding.user_request.lower()
    return (
        "package_tours" in understanding.policy_topics
        or any(value in text for value in ["пакет", "тур", "под ключ"])
    )


def _has_hard_risk(data: dict[str, Any]) -> bool:
    return bool({"visa_manual_review", "manual_review"} & set(data.get("risk_flags", [])))


def _is_confirmation_without_review(understanding: RequestUnderstanding) -> bool:
    text = understanding.user_request.lower()
    return "подтверди" in text and _has_hard_risk(model_to_dict(understanding))


def _looks_like_trip_request(text: str) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in ["поезд", "подбери", "пересчитай", "пересобери", "вариант", "тур"])


def _looks_like_trip_constraint_request(text: str) -> bool:
    lowered = text.lower()
    return any(
        word in lowered
        for word in [
            "бюджет",
            "выбрать",
            "вариант",
            "отель",
            "рейс",
            "требован",
            "прям",
            "5*",
            "не нарушай",
        ]
    )


def _no_feasible_outcome(understanding: RequestUnderstanding) -> str:
    text = understanding.user_request.lower()
    if "без превышения бюджета" in text or "без превышения" in text:
        return "rejection"
    if _has_hard_risk(model_to_dict(understanding)):
        return "escalation"
    return "clarification"


def _no_feasible_message(understanding: RequestUnderstanding) -> str:
    text = understanding.user_request.lower()
    constraints = _constraint_summary(understanding.constraints)
    budget = _format_price(understanding.budget_rub)
    if "без превышения" in text:
        return (
            "Я проверил доступные связки, но жёсткий набор условий не сходится с бюджетом.\n\n"
            f"Ограничения: {constraints}. Бюджет: {budget}.\n"
            "Чтобы продолжить, нужно ослабить одно из условий: бюджет, класс отеля, прямой рейс или другой обязательный фильтр."
        )
    return (
        "В базе нет безопасной связки, которую я могу уверенно рекомендовать под текущие условия.\n\n"
        f"Ограничения: {constraints}. "
        "Предлагаю выбрать, чем можно пожертвовать: ценой, комфортом перелёта или требованиями к отелю."
    )


def _constraint_summary(constraints: list[str]) -> str:
    labels = [_constraint_label(item) for item in constraints]
    labels = [label for label in labels if label]
    return ", ".join(labels) if labels else "жёсткие ограничения не указаны"


def _constraint_label(constraint: str) -> str:
    return {
        "avoid_early_departure": "без раннего вылета",
        "hotel_5_required": "отель 5*",
        "hotel_4plus_required": "отель не ниже 4*",
        "baggage_required": "багаж включён",
        "breakfast_required": "завтрак включён",
        "free_cancellation_required": "бесплатная отмена",
        "direct_flight": "прямой рейс",
        "avoid_night_arrival": "без ночного прилёта",
        "child_in_group": "есть ребёнок в группе",
    }.get(constraint, constraint)


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


__all__ = ["generate_answer", "load_context", "run_agent"]
