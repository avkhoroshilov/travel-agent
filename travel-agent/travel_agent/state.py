from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    user_request: str
    group_id: str | None
    db_path: str | None
    use_llm: bool
    node_trace: list[str]
    understanding: dict[str, Any]
    context_plan: dict[str, Any]
    policy_chunks: list[dict[str, Any]]
    db_context: dict[str, Any]
    final_answer: dict[str, Any]
    validation: dict[str, Any]
    errors: list[str]
    agent_trace: list[dict[str, Any]]
    agent_iterations: int


__all__ = ["AgentState"]
