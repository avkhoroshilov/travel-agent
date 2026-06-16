from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from travel_agent.config import EVAL_RESULTS_DIR, QA_DIR, REFERENCE_DIR, ensure_database
from travel_agent.graph import run_agent
from travel_agent.langsmith_utils import (
    get_langsmith_dataset_name,
    get_langsmith_experiment_prefix,
    run_langsmith_evaluation,
)


QA_PATH = QA_DIR / "qa.jsonl"
FLIGHT_REFERENCE_PATH = REFERENCE_DIR / "flight_recommendations.csv"
HOTEL_REFERENCE_PATH = REFERENCE_DIR / "hotel_recommendations.csv"


def run_eval(
    *,
    category: str | None = None,
    limit: int | None = None,
    output_path: Path | None = None,
    use_llm: bool = False,
) -> dict[str, Any]:
    ensure_database()
    cases = _load_qa_cases()
    if category:
        cases = [case for case in cases if case["category"] == category]
    if limit is not None:
        cases = cases[:limit]

    flight_ref = _load_reference(FLIGHT_REFERENCE_PATH, "recommended_flight_id")
    hotel_ref = _load_reference(HOTEL_REFERENCE_PATH, "recommended_hotel_id")

    results = []
    for case in cases:
        state = run_agent(
            case["user_request"],
            group_id=case.get("group_id"),
            use_llm=use_llm,
            trace_metadata={
                "source": "local_eval",
                "case_id": case["case_id"],
                "category": case["category"],
                "input_channel": case.get("input_channel"),
            },
        )
        final = state["final_answer"]
        expected_entities = case.get("expected_entities") or {}
        entity_checks = {
            key: final.get(key) == expected
            for key, expected in expected_entities.items()
        }
        group_id = case.get("group_id")
        results.append(
            {
                "case_id": case["case_id"],
                "category": case["category"],
                "group_id": group_id,
                "expected_outcome_type": case["expected_outcome_type"],
                "actual_outcome_type": final["outcome_type"],
                "outcome_match": final["outcome_type"] == case["expected_outcome_type"],
                "expected_entities": expected_entities,
                "actual_entities": {
                    "flight_id": final.get("flight_id"),
                    "hotel_id": final.get("hotel_id"),
                    "tour_id": final.get("tour_id"),
                },
                "entity_checks": entity_checks,
                "all_expected_entities_match": all(entity_checks.values()),
                "reference_checks": {
                    "flight": _reference_match(final.get("flight_id"), group_id, flight_ref),
                    "hotel": _reference_match(final.get("hotel_id"), group_id, hotel_ref),
                },
                "validation_ok": state["validation"]["ok"],
                "validation_issues": state["validation"]["issues"],
                "node_trace": state.get("node_trace", []),
                "errors": state.get("errors", []),
            }
        )

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": _summarize(results),
        "cases": results,
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _load_qa_cases() -> list[dict[str, Any]]:
    with QA_PATH.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _load_reference(path: Path, recommendation_field: str) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as file:
        return {
            row["group_id"]: row[recommendation_field]
            for row in csv.DictReader(file)
            if row.get(recommendation_field)
        }


def _reference_match(
    actual: str | None,
    group_id: str | None,
    reference: dict[str, str],
) -> bool | None:
    if not group_id or group_id not in reference or not actual:
        return None
    return actual == reference[group_id]


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    entity_cases = [item for item in results if item["expected_entities"]]
    flight_ref_cases = [
        item for item in results if item["reference_checks"]["flight"] is not None
    ]
    hotel_ref_cases = [
        item for item in results if item["reference_checks"]["hotel"] is not None
    ]
    validation_cases = [item for item in results if item["validation_ok"]]

    return {
        "total_cases": total,
        "outcome_accuracy": _ratio(
            sum(1 for item in results if item["outcome_match"]),
            total,
        ),
        "expected_entity_accuracy": _ratio(
            sum(1 for item in entity_cases if item["all_expected_entities_match"]),
            len(entity_cases),
        ),
        "reference_flight_accuracy": _ratio(
            sum(1 for item in flight_ref_cases if item["reference_checks"]["flight"]),
            len(flight_ref_cases),
        ),
        "reference_hotel_accuracy": _ratio(
            sum(1 for item in hotel_ref_cases if item["reference_checks"]["hotel"]),
            len(hotel_ref_cases),
        ),
        "validation_ok_rate": _ratio(len(validation_cases), total),
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline E2E quality measurements.")
    parser.add_argument("--category", help="Run only one QA category")
    parser.add_argument("--limit", type=int, help="Run only the first N cases")
    parser.add_argument(
        "--output",
        type=Path,
        default=EVAL_RESULTS_DIR / "latest.json",
        help="Path for JSON report",
    )
    parser.add_argument("--json", action="store_true", help="Print full report JSON")
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Use configured LLM nodes during eval. Default keeps eval deterministic.",
    )
    parser.add_argument(
        "--langsmith",
        action="store_true",
        help="Run LangSmith evaluate() instead of the local JSON eval.",
    )
    parser.add_argument(
        "--dataset-name",
        default=get_langsmith_dataset_name(),
        help="LangSmith dataset name for --langsmith.",
    )
    parser.add_argument(
        "--experiment-prefix",
        default=get_langsmith_experiment_prefix(),
        help="LangSmith experiment prefix for --langsmith.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=0,
        help="LangSmith evaluate max_concurrency. 0 keeps execution serial.",
    )
    args = parser.parse_args()

    if args.langsmith:
        result = run_langsmith_evaluation(
            dataset_name=args.dataset_name,
            experiment_prefix=args.experiment_prefix,
            use_llm=args.llm,
            max_concurrency=args.max_concurrency,
        )
        print(result)
        return

    report = run_eval(
        category=args.category,
        limit=args.limit,
        output_path=args.output,
        use_llm=args.llm,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    summary = report["summary"]
    print("Eval summary")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"\nSaved report: {args.output}")


if __name__ == "__main__":
    main()
