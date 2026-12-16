"""Minimal operational API for durable recovery queue visibility.

Run with: uv run uvicorn instant_memory.recovery_api:app --host 127.0.0.1 --port 8001
"""
from __future__ import annotations

from fastapi import FastAPI, Query

from .recovery_queue import list_pending, status_snapshot
from .memory_service import outbox_stats

app = FastAPI(title="Instant-Memory Recovery Status", version="1.0.0")


@app.get("/health")
def health() -> dict:
    snapshot = status_snapshot()
    return {"status": "ok", "recovery_queue": snapshot["totals"]}


@app.get("/recovery/status")
def recovery_status() -> dict:
    snapshot = status_snapshot()
    rows = snapshot["services"]
    service_names = ("extractor", "dedup_engine", "judge_model", "storage")
    services = {}
    for name in service_names:
        matching = [
            row for row in rows
            if row["failed_service"] == name
            or (name == "dedup_engine" and row["failed_service"] == "deduplication")
            or (name == "judge_model" and row["failed_service"] == "verification")
        ]
        waiting = sum(
            row["waiting"] for row in matching
            if row["status"] in {"pending", "unverified", "processing"}
        )
        dead = sum(row["waiting"] for row in matching if row["status"] == "dead_letter")
        services[name] = {
            "status": "down" if dead else "degraded" if waiting else "healthy",
            "waiting": waiting,
            "dead_letter": dead,
        }
    try:
        outbox = outbox_stats()
        secondary_waiting = 0
        for target in ("pinecone", "neo4j"):
            target_stats = outbox.get(target, {})
            counts = target_stats.get("counts", {})
            secondary_waiting += sum(
                int(counts.get(state, 0))
                for state in ("pending", "processing", "failed")
            )
        if secondary_waiting:
            services["storage"]["status"] = "degraded"
            services["storage"]["secondary_sync_waiting"] = secondary_waiting
    except Exception as exc:
        # If MongoDB is unavailable, its outbox cannot be inspected. The
        # independent SQLite queue still reports the affected source inputs.
        outbox = {"status": "unavailable", "error": type(exc).__name__}
        services["storage"]["status"] = "down"

    return {
        "services": services,
        "queue": snapshot["totals"],
        "by_service_and_stage": rows,
        "secondary_sync": outbox,
    }


@app.get("/recovery/pending")
def recovery_pending(limit: int = Query(default=100, ge=1, le=1000)) -> dict:
    return {"items": list_pending(limit=limit)}
