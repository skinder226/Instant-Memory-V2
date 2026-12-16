"""Agent-callable tools for saving memories through the normal pipeline."""
from __future__ import annotations

import json
from uuid import uuid5, NAMESPACE_URL

from langchain_core.tools import BaseTool, tool

from . import recovery_queue
from .save_mem import _save_extracted_memories, extract_memories


def create_agent_memory_tool(user_id: str) -> BaseTool:
    """Create a save tool bound to one user to preserve tenant isolation."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("A valid user_id is required.")
    scoped_user_id = user_id.strip()

    @tool("save_agent_memory")
    def save_agent_memory(observation: str) -> str:
        """Save an observed event, experience, fact, or workflow for this user."""
        if not isinstance(observation, str) or not observation.strip():
            raise ValueError("A non-empty observation is required.")

        job_id = recovery_queue.enqueue_input(
            scoped_user_id, observation, speaker="assistant"
        )
        try:
            extracted = extract_memories(observation, speaker="assistant")
        except Exception as exc:
            recovery_queue.mark_failed(
                job_id, stage="extraction", service="extractor", error=exc
            )
            return json.dumps({
                "status": "unverified",
                "job_id": job_id,
                "failed_stage": "extraction",
                "failed_service": "extractor",
                "error": repr(exc),
            }, ensure_ascii=False)

        if not extracted:
            recovery_queue.complete(job_id)
            return json.dumps(
                {"status": "no_memory_extracted", "memories": []},
                ensure_ascii=False,
            )

        for index, item in enumerate(extracted):
            if isinstance(item, dict):
                item["memory_id"] = str(uuid5(
                    NAMESPACE_URL, f"instant-memory-recovery:{job_id}:{index}"
                ))
        recovery_queue.update_payload(
            job_id,
            {
                "raw_input": observation,
                "speaker": "assistant",
                "extracted": extracted,
            },
            stage="dedup",
        )
        outcomes = _save_extracted_memories(
            scoped_user_id,
            observation,
            extracted,
            "assistant",
            quiet=True,
        )

        results: list[dict[str, str]] = []
        for memory, outcome in zip(extracted, outcomes):
            if outcome.get("status") in {"failed", "unverified", "rejected"}:
                results.append({
                    "status": str(outcome.get("status", "failed")),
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

        failures = [
            item for item in outcomes
            if item.get("status") in {"failed", "unverified"}
        ]
        rejection = next(
            (
                str(item.get("error", ""))
                for item in failures
                if "Memory rejected after 2 NVIDIA NIM correction attempts"
                in str(item.get("error", ""))
            ),
            None,
        )
        if rejection:
            recovery_queue.mark_rejected(job_id, rejection)
        elif failures:
            error = RuntimeError("; ".join(
                str(item.get("error", "save pending")) for item in failures
            ))
            stage, service = recovery_queue.classify_failure(error)
            recovery_queue.mark_failed(
                job_id, stage=stage, service=service, error=error
            )
        else:
            recovery_queue.complete(job_id)

        status = (
            "no_memory_extracted"
            if not outcomes
            else (
                "partial"
                if any(item["status"] in {"failed", "rejected", "unverified"} for item in results)
                else "processed"
            )
        )
        return json.dumps(
            {"status": status, "memories": results},
            ensure_ascii=False,
            default=str,
        )

    return save_agent_memory
