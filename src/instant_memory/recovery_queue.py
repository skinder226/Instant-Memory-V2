"""SQLite-backed durable intake and retry queue.

This queue is deliberately independent of MongoDB so raw inputs survive
MongoDB outages and process restarts. Keep the database on persistent local
storage (or a durable mounted volume); do not place it on an ephemeral disk.
"""
from __future__ import annotations

import json
import os
import random
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

DEFAULT_PATH = Path(os.getenv(
    "INSTANT_MEMORY_RECOVERY_DB",
    str(Path.home() / ".instant_memory" / "recovery.sqlite3"),
))
# Keep automated tests isolated from a developer's real recovery spool.
if "pytest" in sys.modules and "INSTANT_MEMORY_RECOVERY_DB" not in os.environ:
    DEFAULT_PATH = Path(tempfile.gettempdir()) / f"instant-memory-recovery-tests-{os.getpid()}.sqlite3"
MAX_RETRIES = max(1, int(os.getenv("INSTANT_MEMORY_RECOVERY_MAX_RETRIES", "12")))
BASE_BACKOFF = max(0.1, float(os.getenv("INSTANT_MEMORY_RECOVERY_BACKOFF_SECONDS", "2")))
MAX_BACKOFF = max(BASE_BACKOFF, float(os.getenv("INSTANT_MEMORY_RECOVERY_MAX_BACKOFF_SECONDS", "900")))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(path: str | Path | None = None) -> sqlite3.Connection:
    target = Path(path) if path else DEFAULT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(target), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("PRAGMA busy_timeout=30000")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS recovery_jobs (
            job_id TEXT PRIMARY KEY,
            idempotency_key TEXT NOT NULL UNIQUE,
            user_id TEXT NOT NULL,
            status TEXT NOT NULL,
            failed_stage TEXT NOT NULL,
            failed_service TEXT NOT NULL,
            error_type TEXT,
            error_message TEXT,
            rejection_reason TEXT,
            payload_json TEXT NOT NULL,
            retry_count INTEGER NOT NULL DEFAULT 0,
            max_retries INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_attempt_at TEXT,
            next_retry_at REAL NOT NULL DEFAULT 0,
            lease_until REAL,
            lease_token TEXT
        );
        CREATE INDEX IF NOT EXISTS recovery_due_idx
            ON recovery_jobs(status, next_retry_at, lease_until);
        CREATE INDEX IF NOT EXISTS recovery_user_idx
            ON recovery_jobs(user_id, status, created_at);
        CREATE TABLE IF NOT EXISTS recovery_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT NOT NULL,
            from_status TEXT,
            to_status TEXT NOT NULL,
            stage TEXT NOT NULL,
            service TEXT NOT NULL,
            detail TEXT,
            created_at TEXT NOT NULL
        );
    """)
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(recovery_jobs)")}
    if "rejection_reason" not in columns:
        connection.execute("ALTER TABLE recovery_jobs ADD COLUMN rejection_reason TEXT")
    return connection


def enqueue_input(user_id: str, raw_input: str, speaker: str = "user",
                  *, idempotency_key: str | None = None,
                  path: str | Path | None = None) -> str:
    """Durably record raw input before any remote service is called."""
    key = idempotency_key or str(uuid4())
    payload = {"raw_input": raw_input, "speaker": speaker, "extracted": None}
    now = _now()
    with _connect(path) as db:
        row = db.execute(
            "SELECT job_id FROM recovery_jobs WHERE idempotency_key=?", (key,)
        ).fetchone()
        if row:
            return str(row["job_id"])
        job_id = str(uuid4())
        db.execute("""
            INSERT INTO recovery_jobs
            (job_id,idempotency_key,user_id,status,failed_stage,failed_service,
             payload_json,retry_count,max_retries,created_at,updated_at,next_retry_at)
            VALUES (?,?,?,'pending','extraction','extractor',?,0,?,?,?,?)
        """, (job_id, key, user_id, json.dumps(payload), MAX_RETRIES, now, now, time.time() + 180))
        db.execute("""
            INSERT INTO recovery_events
            (job_id,from_status,to_status,stage,service,detail,created_at)
            VALUES (?,NULL,'pending','extraction','durable_intake','input captured',?)
        """, (job_id, now))
    return job_id


def update_payload(job_id: str, payload: dict[str, Any],
                   *, stage: str, path: str | Path | None = None) -> None:
    stage_service = {
        "extraction": "extractor",
        "verification": "judge_model",
        "dedup": "dedup_engine",
        "storage": "storage",
    }.get(stage)
    with _connect(path) as db:
        db.execute(
            """
            UPDATE recovery_jobs
            SET payload_json=?, failed_stage=?,
                failed_service=COALESCE(?, failed_service), updated_at=?
            WHERE job_id=?
            """,
            (json.dumps(payload, default=str), stage, stage_service, _now(), job_id),
        )


def classify_failure(error: Exception | str, *, default_stage: str = "dedup") -> tuple[str, str]:
    """Separate infrastructure outages from deterministic pipeline decisions."""
    message = str(error).casefold()
    error_name = type(error).__name__.casefold() if isinstance(error, Exception) else ""
    combined = f"{error_name} {message}"
    if any(token in combined for token in (
        "pymongo", "mongodb", "mongo", "serverselection", "autoreconnect",
        "networktimeout", "connectionfailure", "writeerror", "pinecone", "neo4j",
    )):
        return "storage", "storage"
    if any(token in combined for token in (
        "jev", "relationshipverificationunavailable", "openrouter",
    )):
        return "verification", "judge_model"
    if "dedup" in combined or "deduplication" in combined:
        return "dedup", "dedup_engine"
    if any(token in combined for token in (
        "nvidia", "groq", "extractor", "apiconnectionerror", "ratelimiterror",
        "internalservererror", "timed out", "timeout", "connectionerror",
        "bad gateway", "gateway timeout",
    )):
        return ("extraction", "extractor") if default_stage == "extraction" else ("verification", "judge_model")
    if default_stage == "extraction":
        return "extraction", "extractor"
    return "dedup", "dedup_engine"


def mark_failed(job_id: str, *, stage: str, service: str, error: Exception,
                path: str | Path | None = None) -> None:
    now = _now()
    with _connect(path) as db:
        row = db.execute("SELECT status,retry_count,max_retries FROM recovery_jobs WHERE job_id=?",
                         (job_id,)).fetchone()
        if not row:
            return
        attempts = int(row["retry_count"]) + 1
        delay = min(MAX_BACKOFF, BASE_BACKOFF * (2 ** min(attempts - 1, 20)))
        delay *= random.uniform(0.8, 1.2)
        status = "dead_letter" if attempts >= int(row["max_retries"]) else "unverified"
        db.execute("""
            UPDATE recovery_jobs SET status=?,failed_stage=?,failed_service=?,
              error_type=?,error_message=?,retry_count=?,last_attempt_at=?,
              next_retry_at=?,lease_until=NULL,lease_token=NULL,updated_at=?
            WHERE job_id=?
        """, (status, stage, service, type(error).__name__, str(error)[:4000],
              attempts, now, time.time() + delay, now, job_id))
        db.execute("""
            INSERT INTO recovery_events
            (job_id,from_status,to_status,stage,service,detail,created_at)
            VALUES (?,?,?,?,?,?,?)
        """, (job_id, row["status"], status, stage, service, str(error)[:1000], now))


def mark_rejected(job_id: str, reason: str, *, path: str | Path | None = None) -> None:
    """Record a healthy judge's final rejection; do not retry it as an outage."""
    now = _now()
    with _connect(path) as db:
        row = db.execute(
            "SELECT status,failed_stage,failed_service FROM recovery_jobs WHERE job_id=?",
            (job_id,),
        ).fetchone()
        if not row:
            return
        db.execute("""
            UPDATE recovery_jobs SET status='rejected',failed_stage='verification',
              failed_service='judge_model',rejection_reason=?,error_message=?,
              updated_at=?,lease_until=NULL,lease_token=NULL
            WHERE job_id=?
        """, (reason[:4000], reason[:4000], now, job_id))
        db.execute("""
            INSERT INTO recovery_events
            (job_id,from_status,to_status,stage,service,detail,created_at)
            VALUES (?,?,'rejected',?,?,?,?)
        """, (job_id, row["status"], row["failed_stage"], "judge_model", reason[:1000], now))


def complete(job_id: str, path: str | Path | None = None) -> None:
    now = _now()
    with _connect(path) as db:
        row = db.execute("SELECT status,failed_stage,failed_service FROM recovery_jobs WHERE job_id=?",
                         (job_id,)).fetchone()
        if not row:
            return
        db.execute("UPDATE recovery_jobs SET status='completed',updated_at=?,lease_until=NULL,lease_token=NULL WHERE job_id=?",
                   (now, job_id))
        db.execute("""
            INSERT INTO recovery_events
            (job_id,from_status,to_status,stage,service,detail,created_at)
            VALUES (?,?,'completed',?,?,?,?)
        """, (job_id, row["status"], row["failed_stage"], row["failed_service"], "pipeline completed", now))


def claim_due(limit: int = 10, *, lease_seconds: int = 120,
              path: str | Path | None = None) -> list[dict[str, Any]]:
    """Atomically lease due jobs; expired worker leases are reclaimable."""
    now = time.time()
    claimed = []
    with _connect(path) as db:
        rows = db.execute("""
            SELECT * FROM recovery_jobs
            WHERE status IN ('pending','unverified','processing')
              AND next_retry_at<=?
              AND (lease_until IS NULL OR lease_until<?)
            ORDER BY created_at ASC LIMIT ?
        """, (now, now, limit)).fetchall()
        for row in rows:
            token = str(uuid4())
            changed = db.execute("""
                UPDATE recovery_jobs SET status='processing',lease_until=?,lease_token=?,
                  last_attempt_at=?,updated_at=?
                WHERE job_id=? AND (lease_until IS NULL OR lease_until<?)
            """, (now + lease_seconds, token, _now(), _now(), row["job_id"], now)).rowcount
            if changed:
                item = dict(row)
                item["lease_token"] = token
                item["payload"] = json.loads(item.pop("payload_json"))
                claimed.append(item)
    return claimed


def release_claim(job_id: str, token: str, path: str | Path | None = None) -> None:
    with _connect(path) as db:
        db.execute("""
            UPDATE recovery_jobs SET status='unverified',lease_until=NULL,lease_token=NULL,
              next_retry_at=?,updated_at=? WHERE job_id=? AND lease_token=?
        """, (time.time(), _now(), job_id, token))


def retry_pending_now(*, path: str | Path | None = None) -> int:
    """Make queued jobs immediately claimable after the owning process stopped.

    This is an operator/test helper for crash recovery. Do not call it while a
    foreground save process or recovery worker is still actively processing
    these jobs; clearing a live lease could cause concurrent attempts.
    """
    now = _now()
    with _connect(path) as db:
        result = db.execute(
            """
            UPDATE recovery_jobs
            SET status=CASE WHEN status='processing' THEN 'unverified' ELSE status END,
                next_retry_at=0, lease_until=NULL, lease_token=NULL, updated_at=?
            WHERE status IN ('pending','unverified','processing')
            """,
            (now,),
        )
        return int(result.rowcount)


def status_snapshot(*, path: str | Path | None = None) -> dict[str, Any]:
    with _connect(path) as db:
        services = db.execute("""
            SELECT failed_service,failed_stage,status,COUNT(*) AS waiting,
                   MIN(created_at) AS oldest_pending,MAX(last_attempt_at) AS last_retry_at
            FROM recovery_jobs WHERE status IN ('pending','unverified','processing','dead_letter')
            GROUP BY failed_service,failed_stage,status
        """).fetchall()
        totals = db.execute("SELECT status,COUNT(*) AS count FROM recovery_jobs GROUP BY status").fetchall()
        return {"services": [dict(row) for row in services],
                "totals": {row["status"]: row["count"] for row in totals}}


def list_pending(*, limit: int = 100, path: str | Path | None = None) -> list[dict[str, Any]]:
    with _connect(path) as db:
        rows = db.execute("""
            SELECT job_id,user_id,status,failed_stage,failed_service,error_type,error_message,
                   rejection_reason,payload_json,retry_count,last_attempt_at,next_retry_at,created_at
            FROM recovery_jobs WHERE status IN ('pending','unverified','processing','dead_letter')
            ORDER BY created_at ASC LIMIT ?
        """, (limit,)).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            items.append(item)
        return items


def recover_once(*, limit: int = 10, path: str | Path | None = None) -> int:
    """Retry due raw inputs; successful saves are idempotent by stable memory IDs."""
    from .save_mem import extract_memories, _save_extracted_memories

    processed = 0
    for job in claim_due(limit=limit, path=path):
        job_id, token = job["job_id"], job["lease_token"]
        try:
            payload = job["payload"]
            extracted = payload.get("extracted")
            if extracted is None:
                extracted = extract_memories(payload["raw_input"], speaker=payload["speaker"])
                from uuid import uuid5, NAMESPACE_URL
                for index, item in enumerate(extracted):
                    if isinstance(item, dict):
                        item["memory_id"] = str(uuid5(
                            NAMESPACE_URL, f"instant-memory-recovery:{job_id}:{index}"
                        ))
                payload["extracted"] = extracted
                update_payload(job_id, payload, stage="dedup", path=path)
            prepared = payload.get("prepared_documents")
            if prepared is not None:
                from .memory_service import save_memory
                outcomes = []
                for document in prepared:
                    metadata = document.setdefault("metadata", {})
                    if isinstance(metadata, dict):
                        metadata["pipeline_status"] = "VERIFIED"
                    outcomes.append(save_memory(document))
            else:
                outcomes = _save_extracted_memories(
                    job["user_id"], payload["raw_input"], extracted,
                    payload["speaker"], payload.get("source_reliability"),
                    quiet=True,
                    checkpoint=lambda documents: update_payload(
                        job_id,
                        {
                            **payload,
                            **({"prepared_documents": documents} if documents else {}),
                        },
                        stage="dedup",
                        path=path,
                    ),
                )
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
                mark_rejected(job_id, rejection, path=path)
            elif not failures:
                complete(job_id, path=path)
            else:
                raise RuntimeError(
                    "; ".join(str(item.get("error", "save pending")) for item in failures)
                )
            processed += 1
        except Exception as exc:
            default_stage = (
                "extraction"
                if job["failed_stage"] == "extraction" and job["payload"].get("extracted") is None
                else "dedup"
            )
            stage, service = classify_failure(exc, default_stage=default_stage)
            mark_failed(job_id, stage=stage, service=service, error=exc, path=path)
        finally:
            release_claim(job_id, token, path=path)
    return processed


def run_recovery_worker(stop_event, *, interval_seconds: float = 5.0) -> None:
    """Long-running process entry point for the durable recovery queue."""
    while not stop_event.is_set():
        try:
            recover_once()
        except Exception:
            import logging
            logging.getLogger(__name__).exception("Recovery worker iteration failed")
        stop_event.wait(interval_seconds)
