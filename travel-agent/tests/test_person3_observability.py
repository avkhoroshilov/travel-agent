from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.csv_to_sql import build_database
from travel_agent.graph import run_agent
from travel_agent.langsmith_utils import (
    build_langsmith_examples,
    create_or_update_langsmith_dataset,
)


@dataclass
class FakeDataset:
    id: str = "dataset-1"


@dataclass
class FakeExample:
    id: str
    metadata: dict


@dataclass
class FakeLangSmithClient:
    examples: list[FakeExample] = field(default_factory=list)
    created_dataset: bool = False

    def has_dataset(self, *, dataset_name: str) -> bool:
        return self.created_dataset

    def read_dataset(self, *, dataset_name: str):
        return FakeDataset()

    def create_dataset(self, dataset_name: str, **kwargs):
        self.created_dataset = True
        return FakeDataset()

    def list_examples(self, dataset_id: str):
        return iter(self.examples)

    def delete_example(self, example_id: str) -> None:
        self.examples = [item for item in self.examples if item.id != example_id]

    def create_example(self, *, dataset_id: str, inputs: dict, outputs: dict, metadata: dict, split: str):
        self.examples.append(FakeExample(id=metadata["case_id"], metadata=metadata))


def test_langsmith_examples_include_qa_and_reference_data():
    examples = build_langsmith_examples(limit=2)

    assert len(examples) == 2
    first = examples[0]
    assert first["inputs"] == {
        "user_request": "Подбери поездку в Стамбул на 5 ночей для семьи с ребёнком, бюджет до 180000 рублей, без ночного прилёта.",
        "group_id": "G-0001",
    }
    assert first["outputs"]["expected_outcome_type"] == "recommendation"
    assert first["outputs"]["expected_entities"] == {
        "flight_id": "FL-102",
        "hotel_id": "HT-045",
    }
    assert first["outputs"]["reference_entities"] == {
        "flight_id": "FL-102",
        "hotel_id": "HT-045",
    }
    assert first["metadata"]["case_id"] == "Q-001"
    assert first["split"] == "test"


def test_create_or_update_langsmith_dataset_uses_idempotent_case_ids():
    client = FakeLangSmithClient(
        examples=[FakeExample(id="Q-001", metadata={"case_id": "Q-001"})],
        created_dataset=True,
    )
    examples = build_langsmith_examples(limit=2)

    result = create_or_update_langsmith_dataset(
        dataset_name="test-dataset",
        examples=examples,
        client=client,
    )

    assert result.total_examples == 2
    assert result.created_examples == 1
    assert result.skipped_examples == 1
    assert {example.metadata["case_id"] for example in client.examples} == {
        "Q-001",
        "Q-002",
    }


def test_run_agent_still_works_without_observability_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    db_path = build_database(tmp_path / "travelers.sqlite")

    result = run_agent(
        "Кто входит в группу G-0001?",
        group_id="G-0001",
        db_path=str(db_path),
        trace_metadata={"case_id": "unit-test"},
    )

    assert result["final_answer"]["outcome_type"] == "info"
    assert result["validation"]["ok"] is True
