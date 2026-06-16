from __future__ import annotations

import argparse
import json

from travel_agent.graph import run_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the travel planning agent.")
    parser.add_argument("request", nargs="?", help="User request text")
    parser.add_argument("--group-id", help="Optional travel group context, e.g. G-0001")
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Use configured OpenAI LLMs. Falls back to deterministic nodes if no key is set.",
    )
    parser.add_argument("--json", action="store_true", help="Print full JSON state")
    args = parser.parse_args()

    if not args.request:
        parser.error("request is required")

    result = run_agent(args.request, group_id=args.group_id, use_llm=args.llm)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    final = result["final_answer"]
    agent_actions = [step["action"] for step in result.get("agent_trace", [])]
    if agent_actions:
        print(f"agent_trace: {' -> '.join(agent_actions)}")
    print(f"node_trace: {' -> '.join(result.get('node_trace', []))}")
    print(f"outcome_type: {final['outcome_type']}")
    print(final["answer"])
    ids = [
        ("flight_id", final.get("flight_id")),
        ("hotel_id", final.get("hotel_id")),
        ("tour_id", final.get("tour_id")),
    ]
    for label, value in ids:
        if value:
            print(f"{label}: {value}")
    if final.get("estimated_total_price") is not None:
        print(f"estimated_total_price: {final['estimated_total_price']}")


if __name__ == "__main__":
    main()
