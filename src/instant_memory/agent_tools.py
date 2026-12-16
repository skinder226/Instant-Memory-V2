"""Agent-callable tools for saving memories through the normal pipeline."""

from __future__ import annotations

import json

from langchain_core.tools import BaseTool, tool

from .save_mem import save_memory


def create_agent_memory_tool(user_id: str) -> BaseTool:
    """Create a save tool bound to one user to preserve tenant isolation."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("A valid user_id is required.")

    scoped_user_id = user_id.strip()

    @tool("save_agent_memory")
    def save_agent_memory(observation: str) -> str:
        """Save an observed event, experience, fact, or workflow for this user.

        Call this only for useful information grounded in the conversation or
        work just completed. Describe procedures as ordered steps when known.
        The memory extractor classifies and validates the content before it is
        saved through the normal deduplication and synchronization pipeline.
        """
        if not isinstance(observation, str) or not observation.strip():
            raise ValueError("A non-empty observation is required.")

        outcomes = save_memory(
            scoped_user_id,
            observation,
            speaker="assistant",
        )

        results: list[dict[str, str]] = []
        for outcome in outcomes:
            result = outcome.get("result") or {}
            item_status = str(outcome.get("status", "processed"))
            results.append({
                "status": item_status,
                "action": str(result.get("action", item_status)),
                "job_id": str(outcome.get("job_id", "")),
                "failed_stage": str(outcome.get("failed_stage", "")),
                "failed_service": str(outcome.get("failed_service", "")),
                "error": str(outcome.get("error", "")),
            })

        status = (
            "no_memory_extracted"
            if not outcomes
            else (
                "unverified"
                if any(item["status"] == "unverified" for item in results)
                else "partial"
                if any(item["status"] in {"failed", "rejected"} for item in results)
                else "processed"
            )
        )
        return json.dumps(
            {"status": status, "memories": results},
            ensure_ascii=False,
            default=str,
        )

    return save_agent_memory
