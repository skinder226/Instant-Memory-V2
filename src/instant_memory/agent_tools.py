"""Agent-callable tools for saving memories through the normal pipeline."""

from __future__ import annotations

import json

from langchain_core.tools import BaseTool, tool

from .save_mem import _save_extracted_memories, extract_memories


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

        extracted = extract_memories(observation, speaker="assistant")
        outcomes = _save_extracted_memories(
            scoped_user_id,
            observation,
            extracted,
            "assistant",
            quiet=True,
        )

        results: list[dict[str, str]] = []
        for memory, outcome in zip(extracted, outcomes):
            if outcome.get("status") == "failed":
                results.append({
                    "status": "failed",
                    "error": str(outcome.get("error", "Memory save failed.")),
                })
                continue
            result = outcome.get("result") or {}
            results.append({
                "status": str(outcome.get("status", "processed")),
                "action": str(result.get("action", "processed")),
                "memory_type": str(memory.get("memory_type", "unknown"))
                if isinstance(memory, dict)
                else "unknown",
                "content": str(memory.get("content", ""))
                if isinstance(memory, dict)
                else "",
            })

        status = (
            "no_memory_extracted"
            if not extracted
            else (
                "partial"
                if any(item["status"] == "failed" for item in results)
                else "processed"
            )
        )
        return json.dumps(
            {"status": status, "memories": results},
            ensure_ascii=False,
        )

    return save_agent_memory
