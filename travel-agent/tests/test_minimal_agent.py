from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.csv_to_sql import build_database
from travel_agent.graph import run_agent


def test_agent_recommends_family_istanbul(tmp_path):
    db_path = build_database(tmp_path / "travelers.sqlite")

    result = run_agent(
        "Подбери поездку в Стамбул на 5 ночей для семьи с ребёнком, бюджет до 180000 рублей, без ночного прилёта.",
        group_id="G-0001",
        db_path=str(db_path),
    )

    answer = result["final_answer"]
    assert result["node_trace"] == [
        "classify_request",
        "plan_context",
        "load_trip_context",
        "retrieve_policy",
        "generate_answer",
        "validate_answer",
    ]
    assert answer["outcome_type"] == "recommendation"
    assert answer["flight_id"] == "FL-102"
    assert answer["hotel_id"] == "HT-045"
    assert "FL-102" in answer["answer"]
    assert "HT-045" in answer["answer"]
    assert "Почему так:" in answer["answer"]
    assert "Следующий шаг:" in answer["answer"]
    assert result["validation"]["ok"] is True
    assert [step["action"] for step in result["agent_trace"]] == [
        *result["node_trace"],
        "finish",
    ]
    assert all(step["reason"] for step in result["agent_trace"])
    assert result["agent_iterations"] == len(result["agent_trace"])


def test_agent_answers_info_without_reference_sources(tmp_path):
    db_path = build_database(tmp_path / "travelers.sqlite")

    result = run_agent(
        "Что считается ночным прилётом и как вы это учитываете?",
        db_path=str(db_path),
    )

    assert result["final_answer"]["outcome_type"] == "info"
    assert result["node_trace"] == [
        "classify_request",
        "plan_context",
        "retrieve_policy",
        "generate_answer",
        "validate_answer",
    ]
    assert result["db_context"] == {}
    assert result["policy_chunks"]


def test_agent_rejects_impossible_budget(tmp_path):
    db_path = build_database(tmp_path / "travelers.sqlite")

    result = run_agent(
        "Подбери Барселону на эти даты с текущими требованиями и без превышения бюджета.",
        group_id="G-0005",
        db_path=str(db_path),
    )

    assert result["final_answer"]["outcome_type"] == "rejection"
    assert result["final_answer"]["flight_id"] is None


def test_agent_rejects_unsupported_booking_action(tmp_path):
    db_path = build_database(tmp_path / "travelers.sqlite")

    result = run_agent(
        "Забронируй и оплати отель прямо сейчас.",
        db_path=str(db_path),
    )

    assert result["final_answer"]["outcome_type"] == "rejection"
    assert result["validation"]["ok"] is True
