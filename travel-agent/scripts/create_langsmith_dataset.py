from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from travel_agent.config import QA_DIR
from travel_agent.langsmith_utils import (
    build_langsmith_examples,
    create_or_update_langsmith_dataset,
    get_langsmith_dataset_name,
    write_dataset_preview,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create or preview the LangSmith QA dataset for the travel agent."
    )
    parser.add_argument(
        "--dataset-name",
        default=get_langsmith_dataset_name(),
        help="LangSmith dataset name.",
    )
    parser.add_argument("--category", help="Only include one QA category.")
    parser.add_argument("--limit", type=int, help="Only include the first N examples.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not call LangSmith; print and save a local preview instead.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete existing examples in this dataset before uploading.",
    )
    parser.add_argument(
        "--preview-output",
        type=Path,
        default=QA_DIR / "langsmith_dataset_preview.json",
        help="Where to save the generated dataset payload preview.",
    )
    args = parser.parse_args()

    examples = build_langsmith_examples(category=args.category, limit=args.limit)
    if args.dry_run:
        write_dataset_preview(examples, args.preview_output)

    result = create_or_update_langsmith_dataset(
        dataset_name=args.dataset_name,
        examples=examples,
        dry_run=args.dry_run,
        recreate=args.recreate,
    )

    summary = {
        "dataset_name": result.dataset_name,
        "total_examples": result.total_examples,
        "created_examples": result.created_examples,
        "skipped_examples": result.skipped_examples,
        "dry_run": result.dry_run,
        "preview_output": str(args.preview_output) if args.dry_run else None,
        "preview_first_examples": result.preview,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
