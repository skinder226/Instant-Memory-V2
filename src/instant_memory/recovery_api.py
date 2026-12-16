"""Minimal operational API for durable recovery queue visibility.

Run with: uv run uvicorn instant_memory.recovery_api:app --host 127.0.0.1 --port 8001
"""
from __future__ import annotations

from fastapi import FastAPI, Query

from .recovery_queue import list_pending, status_snapshot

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
    return {"services": services, "queue": snapshot["totals"], "by_service_and_stage": rows}


@app.get("/recovery/pending")
def recovery_pending(limit: int = Query(default=100, ge=1, le=1000)) -> dict:
    return {"items": list_pending(limit=limit)}
