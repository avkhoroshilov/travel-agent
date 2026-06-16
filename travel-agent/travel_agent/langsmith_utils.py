from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

from travel_agent.config import QA_DIR, REFERENCE_DIR


DEFAULT_LANGSMITH_PROJECT = "travel-agent"
DEFAULT_LANGSMITH_DATASET = "travel-agent-qa"
DEFAULT_LANGSMITH_EXPERIMENT_PREFIX = "travel-agent-eval"


@dataclass(frozen=True)
class DatasetBuildResult:
    dataset_name: str
    total_examples: int
    created_examples: int
    skipped_examples: int
    dry_run: bool
    preview: list[dict[str, Any]]


def get_langsmith_project() -> str:
    return os.getenv("LANGSMITH_PROJECT") or DEFAULT_LANGSMITH_PROJECT


def get_langsmith_dataset_name() -> str:
    return os.getenv("TRAVEL_AGENT_LANGSMITH_DATASET") or DEFAULT_LANGSMITH_DATASET


def get_langsmith_experiment_prefix() -> str:
    return (
        os.getenv("TRAVEL_AGENT_LANGSMITH_EXPERIMENT_PREFIX")
        or DEFAULT_LANGSMITH_EXPERIMENT_PREFIX
    )


def load_qa_cases(qa_path: Path | None = None) -> list[dict[str, Any]]:
    path = qa_path or QA_DIR / "qa.jsonl"
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_reference_by_group(reference_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    base = reference_dir or REFERENCE_DIR
    flights = _read_reference_csv(base / "flight_recommendations.csv")
    hotels = _read_reference_csv(base / "hotel_recommendations.csv")
    group_ids = sorted(set(flights) | set(hotels))

    result: dict[str, dict[str, Any]] = {}
    for group_id in group_ids:
        flight = flights.get(group_id, {})
        hotel = hotels.get(group_id, {})
        result[group_id] = {
            "flight_id": flight.get("recommended_flight_id"),
            "alternative_flight_id": flight.get("alternative_flight_id"),
            "hotel_id": hotel.get("recommended_hotel_id"),
            "alternative_hotel_id": hotel.get("alternative_hotel_id"),
            "flight_status": flight.get("status"),
            "hotel_status": hotel.get("status"),
            "flight_rationale": flight.get("decision_rationale"),
            "hotel_rationale": hotel.get("decision_rationale"),
            "scenario_id": flight.get("scenario_id") or hotel.get("scenario_id"),
        }
    return result


def build_langsmith_examples(
    *,
    qa_path: Path | None = None,
    reference_dir: Path | None = None,
    category: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    cases = load_qa_cases(qa_path)
    if category:
        cases = [case for case in cases if case["category"] == category]
    if limit is not None:
        cases = cases[:limit]

    references = load_reference_by_group(reference_dir)
    examples: list[dict[str, Any]] = []
    for case in cases:
        group_id = case.get("group_id")
        reference = references.get(group_id or "", {})
        examples.append(
            {
                "inputs": {
                    "user_request": case["user_request"],
                    "group_id": group_id,
                },
                "outputs": {
                    "expected_outcome_type": case["expected_outcome_type"],
                    "expected_entities": case.get("expected_entities") or {},
                    "reference_entities": _clean_none(
                        {
                            "flight_id": reference.get("flight_id"),
                            "hotel_id": reference.get("hotel_id"),
                        }
                    ),
                    "reference_status": _clean_none(
                        {
                            "flight": reference.get("flight_status"),
                            "hotel": reference.get("hotel_status"),
                        }
                    ),
                },
                "metadata": _clean_none(
                    {
                        "case_id": case["case_id"],
                        "category": case["category"],
                        "input_channel": case.get("input_channel"),
                        "group_id": group_id,
                        "notes": case.get("notes"),
                        "scenario_id": reference.get("scenario_id"),
                        "flight_rationale": reference.get("flight_rationale"),
                        "hotel_rationale": reference.get("hotel_rationale"),
                    }
                ),
                "split": _split_for_case(case),
            }
        )
    return examples


def create_or_update_langsmith_dataset(
    *,
    dataset_name: str | None = None,
    examples: list[dict[str, Any]] | None = None,
    client: Any | None = None,
    dry_run: bool = False,
    recreate: bool = False,
) -> DatasetBuildResult:
    name = dataset_name or get_langsmith_dataset_name()
    payload = examples if examples is not None else build_langsmith_examples()
    preview = payload[:5]

    if dry_run:
        return DatasetBuildResult(
            dataset_name=name,
            total_examples=len(payload),
            created_examples=0,
            skipped_examples=0,
            dry_run=True,
            preview=preview,
        )

    langsmith_client = client or make_langsmith_client()
    dataset = _ensure_dataset(langsmith_client, name)

    if recreate:
        for example in langsmith_client.list_examples(dataset_id=dataset.id):
            langsmith_client.delete_example(example.id)

    existing_case_ids = {
        (getattr(example, "metadata", None) or {}).get("case_id")
        for example in langsmith_client.list_examples(dataset_id=dataset.id)
    }

    created = 0
    skipped = 0
    for item in payload:
        case_id = item["metadata"]["case_id"]
        if case_id in existing_case_ids:
            skipped += 1
            continue
        langsmith_client.create_example(
            dataset_id=dataset.id,
            inputs=item["inputs"],
            outputs=item["outputs"],
            metadata=item["metadata"],
            split=item["split"],
        )
        created += 1

    return DatasetBuildResult(
        dataset_name=name,
        total_examples=len(payload),
        created_examples=created,
        skipped_examples=skipped,
        dry_run=False,
        preview=preview,
    )


def make_langsmith_client() -> Any:
    try:
        from langsmith import Client
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("Install langsmith to use LangSmith dataset/eval features.") from exc
    return Client()


def make_langsmith_target(
    *,
    use_llm: bool = False,
    dataset_name: str | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        from travel_agent.graph import run_agent

        state = run_agent(
            inputs["user_request"],
            group_id=inputs.get("group_id"),
            use_llm=use_llm,
            trace_metadata={
                "source": "langsmith_evaluate",
                "dataset": dataset_name or get_langsmith_dataset_name(),
            },
        )
        final = state["final_answer"]
        return {
            "outcome_type": final.get("outcome_type"),
            "answer": final.get("answer"),
            "flight_id": final.get("flight_id"),
            "hotel_id": final.get("hotel_id"),
            "tour_id": final.get("tour_id"),
            "estimated_total_price": final.get("estimated_total_price"),
            "requires_human_review": final.get("requires_human_review"),
            "validation_ok": state.get("validation", {}).get("ok"),
            "validation_issues": state.get("validation", {}).get("issues", []),
            "node_trace": state.get("node_trace", []),
        }

    return target


def run_langsmith_evaluation(
    *,
    dataset_name: str | None = None,
    experiment_prefix: str | None = None,
    use_llm: bool = False,
    max_concurrency: int = 0,
    client: Any | None = None,
) -> Any:
    try:
        from langsmith import evaluate
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("Install langsmith to use LangSmith eval features.") from exc

    name = dataset_name or get_langsmith_dataset_name()
    return evaluate(
        make_langsmith_target(use_llm=use_llm, dataset_name=name),
        data=name,
        evaluators=[
            outcome_type_evaluator,
            expected_entities_evaluator,
            reference_entities_evaluator,
            validation_ok_evaluator,
        ],
        metadata={
            "project": get_langsmith_project(),
            "use_llm": use_llm,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        },
        experiment_prefix=experiment_prefix or get_langsmith_experiment_prefix(),
        max_concurrency=max_concurrency,
        client=client,
        blocking=True,
    )


def outcome_type_evaluator(run: Any, example: Any) -> dict[str, Any]:
    expected = _example_outputs(example).get("expected_outcome_type")
    actual = _run_outputs(run).get("outcome_type")
    return {
        "key": "outcome_match",
        "score": actual == expected,
        "comment": f"expected={expected}, actual={actual}",
    }


def expected_entities_evaluator(run: Any, example: Any) -> dict[str, Any]:
    expected_entities = _example_outputs(example).get("expected_entities") or {}
    outputs = _run_outputs(run)
    if not expected_entities:
        return {"key": "expected_entities_match", "score": True}

    matches = {
        key: outputs.get(key) == expected
        for key, expected in expected_entities.items()
    }
    return {
        "key": "expected_entities_match",
        "score": all(matches.values()),
        "comment": json.dumps(matches, ensure_ascii=False),
    }


def reference_entities_evaluator(run: Any, example: Any) -> dict[str, Any]:
    reference_entities = _example_outputs(example).get("reference_entities") or {}
    outputs = _run_outputs(run)
    matches = {
        key: outputs.get(key) == expected
        for key, expected in reference_entities.items()
        if expected
    }
    if not matches:
        return {"key": "reference_entities_match", "score": None}
    return {
        "key": "reference_entities_match",
        "score": all(matches.values()),
        "comment": json.dumps(matches, ensure_ascii=False),
    }


def validation_ok_evaluator(run: Any, example: Any) -> dict[str, Any]:
    outputs = _run_outputs(run)
    return {
        "key": "validation_ok",
        "score": bool(outputs.get("validation_ok")),
        "comment": json.dumps(outputs.get("validation_issues", []), ensure_ascii=False),
    }


def maybe_trace_langfuse_agent_run(
    *,
    user_request: str,
    group_id: str | None,
    result: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> None:
    try:
        client = make_langfuse_client()
        if client is None:
            return

        final = result.get("final_answer", {})
        event = client.create_event(
            name="travel_agent.run",
            input={"user_request": user_request, "group_id": group_id},
            output=final,
            metadata={
                "node_trace": result.get("node_trace", []),
                "validation": result.get("validation", {}),
                **(metadata or {}),
            },
        )
        validation = result.get("validation", {})
        client.create_score(
            name="validation_ok",
            value=bool(validation.get("ok")),
            trace_id=getattr(event, "trace_id", None),
            data_type="BOOLEAN",
        )
        client.flush()
    except Exception:
        pass


def make_langfuse_client() -> Any | None:
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        return None
    try:
        from langfuse import Langfuse
    except ImportError:
        return None
    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        host=os.getenv("LANGFUSE_HOST"),
        environment=os.getenv("TRAVEL_AGENT_ENV", "local"),
        release=os.getenv("TRAVEL_AGENT_RELEASE"),
        tracing_enabled=True,
    )


def _ensure_dataset(client: Any, dataset_name: str) -> Any:
    if client.has_dataset(dataset_name=dataset_name):
        return client.read_dataset(dataset_name=dataset_name)
    return client.create_dataset(
        dataset_name,
        description="QA dataset for the academic travel-agent LangGraph workflow.",
        metadata={
            "project": get_langsmith_project(),
            "source": "data/qa/qa.jsonl + data/reference/*.csv",
        },
    )


def _read_reference_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return {
            row["group_id"]: row
            for row in csv.DictReader(file)
            if row.get("group_id")
        }


def _split_for_case(case: dict[str, Any]) -> str:
    category = case.get("category")
    if category in {"edge_case", "escalation", "preference_conflict"}:
        return "stress"
    if category in {"info", "clarification"}:
        return "dev"
    return "test"


def _clean_none(data: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if value is not None}


def _run_outputs(run: Any) -> dict[str, Any]:
    outputs = getattr(run, "outputs", None)
    if isinstance(outputs, dict):
        return outputs
    if isinstance(run, dict):
        return run.get("outputs", run)
    return {}


def _example_outputs(example: Any) -> dict[str, Any]:
    outputs = getattr(example, "outputs", None)
    if isinstance(outputs, dict):
        return outputs
    if isinstance(example, dict):
        return example.get("outputs", example)
    return {}


def write_dataset_preview(examples: Iterable[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(list(examples), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


__all__ = [
    "DEFAULT_LANGSMITH_DATASET",
    "DEFAULT_LANGSMITH_EXPERIMENT_PREFIX",
    "DEFAULT_LANGSMITH_PROJECT",
    "DatasetBuildResult",
    "build_langsmith_examples",
    "create_or_update_langsmith_dataset",
    "get_langsmith_dataset_name",
    "get_langsmith_experiment_prefix",
    "get_langsmith_project",
    "load_qa_cases",
    "load_reference_by_group",
    "make_langsmith_target",
    "maybe_trace_langfuse_agent_run",
    "run_langsmith_evaluation",
    "write_dataset_preview",
]
