# instant_memory/outbox_worker.py
"""
Outbox worker: keeps Pinecone and Neo4j in sync with MongoDB.

    python -m instant_memory.outbox_worker                 run forever
    python -m instant_memory.outbox_worker --backfill      queue MongoDB memories for reconciliation, then exit
    python -m instant_memory.outbox_worker --backfill --user-id U
    python -m instant_memory.outbox_worker --retry-failed  requeue rows that exhausted retries
    python -m instant_memory.outbox_worker --stats         print backlog numbers, then exit

How it works
------------
* The engine writes ONE outbox row per memory, with independent state for
  each target (pinecone, neo4j): pending -> processing -> completed | failed.
* Rows are claimed atomically with a lease, so you can run any number of
  worker processes. A worker that crashes mid-row loses its lease and the
  row is picked up again.
* The memory is read from MongoDB at processing time, so the index always
  receives the latest state. All operations are idempotent.
* A completed/failed result is written with a filter on the row `version`.
  If the engine queued a newer change meanwhile, the stale result is
  dropped and the row stays pending for the newer change.
* Failures retry with exponential backoff and jitter, then become "failed"
  (dead letter) after WORKER_MAX_ATTEMPTS. SIGTERM/SIGINT finish the current
  row and exit cleanly.

Neo4j graph model written by this worker (the engine's graph search reads it)
    (:Memory {user_id, memory_id, status, ...})-[:MENTIONS]->(:Entity {user_id, key, name, type})
    (:Entity)-[:WORKS_AT|MEMBER_OF|HAS_NAME|... {user_id, memory_id}]->(:Entity)
Entities are scoped per user. `key` is the lowercase, trimmed entity name.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import signal
import threading
import time
from datetime import timedelta
from typing import Callable
from uuid import uuid4

from pymongo import ASCENDING, ReturnDocument

from instant_memory.config import (
    Settings,
    close_all,
    get_embedder,
    get_engine,
    get_neo4j_driver,
    get_pinecone_index,
    get_settings,
)
from instant_memory.deduplication_engine import (
    DeduplicationEngine,
    embedding_text,
    normalize_relationship_predicate,
    utc_now,
)
from instant_memory.memory_service import outbox_stats

logger = logging.getLogger("instant_memory.outbox_worker")

try:  # Deleting from a namespace that does not exist yet is not an error.
    from pinecone.exceptions import NotFoundException
except Exception:  # pragma: no cover
    NotFoundException = None


GRAPH_SCHEMA = [
    "CREATE CONSTRAINT memory_identity IF NOT EXISTS "
    "FOR (m:Memory) REQUIRE (m.user_id, m.memory_id) IS UNIQUE",
    "CREATE CONSTRAINT entity_identity IF NOT EXISTS "
    "FOR (e:Entity) REQUIRE (e.user_id, e.key) IS UNIQUE",
    "CREATE CONSTRAINT event_identity IF NOT EXISTS "
    "FOR (e:Event) REQUIRE (e.user_id, e.event_key) IS UNIQUE",
    "CREATE CONSTRAINT event_action_identity IF NOT EXISTS "
    "FOR (a:EventAction) REQUIRE "
    "(a.user_id, a.event_key, a.order) IS UNIQUE",
    "CREATE CONSTRAINT procedure_identity IF NOT EXISTS "
    "FOR (p:Procedure) REQUIRE (p.user_id, p.procedure_key) IS UNIQUE",
    "CREATE CONSTRAINT procedure_step_identity IF NOT EXISTS "
    "FOR (s:ProcedureStep) REQUIRE "
    "(s.user_id, s.procedure_key, s.order) IS UNIQUE",
]
MAX_STALE_SYNC_RETRIES = 3

# Remove the relationships this memory created. Must run BEFORE the
# MENTIONS links are replaced, because it finds them through MENTIONS.
Q_REMOVE_RELATIONSHIPS = """
MATCH ()-[r]->()
WHERE r.user_id = $user_id
  AND r.memory_id = $memory_id
WITH DISTINCT r
DELETE r
"""

Q_UPSERT_MEMORY = """
MERGE (m:Memory {user_id: $user_id, memory_id: $memory_id})
WITH m
WHERE coalesce(m.revision, 0) <= $revision
SET m.status = $status,
    m.memory_type = $memory_type,
    m.category = $category,
    m.importance = $importance,
    m.confidence = $confidence,
    m.stability = $stability,
    m.reusability = $reusability,
    m.revision = $revision,
    m.fingerprint = $fingerprint,
    m.timespan_start = $timespan_start,
    m.timespan_end = $timespan_end,
    m.valid_from = $valid_from,
    m.valid_until = $valid_until,
    m.is_current = $is_current,
    m.source_timestamp = $source_timestamp,
    m.source_speaker = $source_speaker,
    m.source_type = $source_type,
    m.metadata_json = $metadata_json,
    m.typed_details_json = $typed_details_json,
    m.updated_at = $updated_at
WITH m
OPTIONAL MATCH (m)-[old:MENTIONS]->(:Entity)
DELETE old
WITH DISTINCT m
RETURN m.revision AS revision
"""

Q_LINK_ENTITIES = """
MATCH (m:Memory {user_id: $user_id, memory_id: $memory_id})
UNWIND $entities AS ent
MERGE (e:Entity {user_id: $user_id, key: ent.key})
SET e.name = coalesce(e.name, ent.name),
    e.type = CASE WHEN ent.type <> '' THEN ent.type
                  ELSE coalesce(e.type, '') END
MERGE (m)-[:MENTIONS]->(e)
"""

Q_DELETE_MEMORY = """
MATCH (m:Memory {user_id: $user_id, memory_id: $memory_id})
OPTIONAL MATCH (m)-[:MENTIONS]->(e:Entity)
WITH m, collect(e.key) AS keys
DETACH DELETE m
RETURN keys
"""

Q_DELETE_ORPHAN_ENTITIES = """
UNWIND $keys AS key
MATCH (e:Entity {user_id: $user_id, key: key})
WHERE NOT (e)--()
DELETE e
"""

Q_DELETE_ORPHAN_TYPED_NODES = """
MATCH (n)
WHERE n.user_id = $user_id
  AND (n:Event OR n:EventAction OR n:Procedure OR n:ProcedureStep)
  AND NOT (n)--()
DELETE n
"""

Q_LINK_EVENT = """
MATCH (m:Memory {user_id: $user_id, memory_id: $memory_id})
MERGE (e:Event {user_id: $user_id, event_key: $event_key})
SET e.event_id = $event_id,
    e.location = $location,
    e.outcome = $outcome,
    e.context = $context,
    e.timespan_start = $timespan_start,
    e.timespan_end = $timespan_end
MERGE (m)-[:DESCRIBES_EVENT {
    user_id: $user_id, memory_id: $memory_id
}]->(e)
"""

Q_LINK_EVENT_ACTION = """
MATCH (e:Event {user_id: $user_id, event_key: $event_key})
MERGE (a:EventAction {
    user_id: $user_id, event_key: $event_key,
    memory_id: $memory_id, order: $order
})
SET a.action = $action,
    a.actor = $actor,
    a.event_time = $event_time
MERGE (e)-[:HAS_ACTION {
    user_id: $user_id, memory_id: $memory_id, order: $order
}]->(a)
"""

Q_LINK_EVENT_PARTICIPANT = """
MATCH (e:Event {user_id: $user_id, event_key: $event_key})
MATCH (p:Entity {user_id: $user_id, key: $participant_key})
MERGE (e)-[:HAS_PARTICIPANT {
    user_id: $user_id, memory_id: $memory_id
}]->(p)
"""

Q_LINK_PROCEDURE = """
MATCH (m:Memory {user_id: $user_id, memory_id: $memory_id})
MERGE (p:Procedure {user_id: $user_id, procedure_key: $procedure_key})
SET p.procedure_id = $procedure_id,
    p.name = $name,
    p.purpose = $purpose,
    p.status = $status,
    p.version = $version
MERGE (m)-[:DESCRIBES_PROCEDURE {
    user_id: $user_id, memory_id: $memory_id
}]->(p)
"""

Q_LINK_PROCEDURE_STEP = """
MATCH (p:Procedure {user_id: $user_id, procedure_key: $procedure_key})
MERGE (s:ProcedureStep {
    user_id: $user_id, procedure_key: $procedure_key,
    memory_id: $memory_id, order: $order
})
SET s.action = $action,
    s.condition = $condition,
    s.expected_output = $expected_output,
    s.failure_handling = $failure_handling,
    s.alternatives_json = $alternatives_json
MERGE (p)-[:HAS_STEP {
    user_id: $user_id, memory_id: $memory_id, order: $order
}]->(s)
"""

Q_LINK_NEXT_PROCEDURE_STEP = """
MATCH (p:ProcedureStep {
    user_id: $user_id, procedure_key: $procedure_key,
    memory_id: $memory_id, order: $previous_order
})
MATCH (n:ProcedureStep {
    user_id: $user_id, procedure_key: $procedure_key,
    memory_id: $memory_id, order: $order
})
MERGE (p)-[:NEXT_STEP {
    user_id: $user_id, memory_id: $memory_id
}]->(n)
"""


class OutboxWorker:

    def __init__(
        self,
        engine: DeduplicationEngine,
        *,
        pinecone_index=None,
        neo4j_driver=None,
        embed: Callable[[str], list[float]] | None = None,
        embedding_dimensions: int | None = None,
        lease_seconds: int = 120,
        max_attempts: int = 8,
        backoff_base: float = 5.0,
        backoff_cap: float = 600.0,
        idle_seconds: float = 2.0,
        stop_event: threading.Event | None = None,
    ):
        if pinecone_index is not None and embed is None:
            raise ValueError("embed is required when pinecone_index is set.")

        self.engine = engine
        self.pinecone = pinecone_index
        self.neo4j = neo4j_driver
        self.embed = embed
        self.embedding_dimensions = embedding_dimensions

        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.idle_seconds = idle_seconds
        self.stop = stop_event or threading.Event()

        self.targets: list[str] = []

        if pinecone_index is not None:
            self.targets.append("pinecone")

        if neo4j_driver is not None:
            self.targets.append("neo4j")

    # --------------------------------------------------------
    # Claim / complete / fail
    # --------------------------------------------------------

    def _claim(self, target: str) -> dict | None:
        """Atomically take one eligible row for this target."""
        now = utc_now()

        status = f"{target}.status"
        next_at = f"{target}.next_attempt_at"
        locked = f"{target}.locked_until"
        claim_token = f"{target}.claim_token"

        return self.engine.outbox.find_one_and_update(
            {
                "$or": [
                    # Ready (and past its backoff delay).
                    {
                        status: "pending",
                        "$or": [{next_at: None}, {next_at: {"$lte": now}}],
                    },
                    # A worker died: its lease expired.
                    {status: "processing", locked: {"$lt": now}},
                ]
            },
            {
                "$set": {
                    status: "processing",
                    locked: now + timedelta(seconds=self.lease_seconds),
                    claim_token: str(uuid4()),
                },
                "$inc": {f"{target}.attempts": 1},
            },
            sort=[("updated_at", ASCENDING)],
            return_document=ReturnDocument.AFTER,
        )

    def _finish(self, target: str, row: dict, fields: dict, outcome: str) -> bool:
        claim_token = (row.get(target) or {}).get("claim_token")
        if not isinstance(claim_token, str) or not claim_token:
            return False
        result = self.engine.outbox.update_one(
            # Version and claim guards fence stale workers from newer work.
            {
                "_id": row["_id"],
                "version": row["version"],
                f"{target}.claim_token": claim_token,
            },
            {"$set": {
                **{f"{target}.{k}": v for k, v in fields.items()},
                f"{target}.claim_token": None,
            }},
        )

        if result.matched_count == 0:
            logger.info(
                "%s %s memory_id=%s skipped: a newer change was queued "
                "while processing",
                target, outcome, row["memory_id"],
            )
            return False
        return True

    def _complete(self, target: str, row: dict) -> bool:
        finished = self._finish(
            target,
            row,
            {
                "status": "completed",
                "error": None,
                "synced_at": utc_now(),
                "locked_until": None,
                "next_attempt_at": None,
            },
            "completed",
        )
        if not finished:
            return False
        self._set_memory_sync_status(target, row, "completed", None)
        operation_id = row.get("operation_id")
        if operation_id:
            self.engine._complete_if_synchronized(operation_id)
        return True

    def _backoff(self, attempts: int) -> float:
        delay = min(self.backoff_cap, self.backoff_base * (2 ** (attempts - 1)))
        return delay * random.uniform(0.8, 1.2)

    def _fail(self, target: str, row: dict, exc: Exception):
        attempts = row[target]["attempts"]  # already counted by _claim
        detail = str(exc).strip()
        error = (
            f"{type(exc).__name__}: {detail}"
            if detail
            else repr(exc)
        )[:1000]

        if attempts >= self.max_attempts:
            logger.error(
                "%s sync FAILED permanently memory_id=%s after %d attempts: %s",
                target, row["memory_id"], attempts, error,
            )

            fields = {
                "status": "failed",
                "error": error,
                "locked_until": None,
                "next_attempt_at": None,
            }
        else:
            delay = self._backoff(attempts)

            logger.warning(
                "%s sync failed memory_id=%s (attempt %d/%d), retry in %.0fs: %s",
                target, row["memory_id"], attempts, self.max_attempts,
                delay, error,
            )

            fields = {
                "status": "pending",
                "error": error,
                "locked_until": None,
                "next_attempt_at": utc_now() + timedelta(seconds=delay),
            }

        if not self._finish(target, row, fields, "failure"):
            return
        memory_status = "failed" if attempts >= self.max_attempts else "pending"
        self._set_memory_sync_status(target, row, memory_status, error)

    # --------------------------------------------------------
    # Pinecone
    # --------------------------------------------------------

    def _pinecone_delete(self, memory_id: str, namespace: str):
        try:
            self.pinecone.delete(ids=[memory_id], namespace=namespace)
        except Exception as exc:
            if NotFoundException is not None and isinstance(exc, NotFoundException):
                return

            raise

    def _verify_pinecone_vector(self, memory_id: str, namespace: str) -> bool:
        """Confirm the vector is visible after upsert or delete."""
        for attempt in range(5):
            try:
                response = self.pinecone.fetch(ids=[memory_id], namespace=namespace)
                if isinstance(response, dict):
                    vectors = response.get("vectors", {})
                else:
                    vectors = getattr(response, "vectors", {}) or {}
                    if hasattr(vectors, "to_dict"):
                        vectors = vectors.to_dict()
                if memory_id in vectors:
                    return True
            except Exception:
                if attempt == 4:
                    raise
            time.sleep(1)
        return False

    def _set_memory_sync_status(
        self,
        target: str,
        row: dict,
        status: str,
        error: str | None,
    ) -> None:
        """Mirror the outbox result on the authoritative MongoDB memory."""
        memory_filter = {
            "user_id": row["user_id"],
            "memory_id": row["memory_id"],
        }
        memory_revision = row.get("memory_revision")
        if isinstance(memory_revision, int):
            memory_filter["revision"] = memory_revision
        self.engine.memories.update_one(
            memory_filter,
            {
                "$set": {
                    f"sync_status.{target}.status": status,
                    f"sync_status.{target}.error": error,
                    f"sync_status.{target}.updated_at": utc_now(),
                }
            },
        )

    def _sync_pinecone(self, row: dict, memory: dict | None):
        memory_id = row["memory_id"]
        namespace = row["user_id"]  # the engine queries this namespace

        if memory is None or memory.get("status") not in {"active", "superseded"}:
            self._pinecone_delete(memory_id, namespace)
            return

        vector = self.embed(
            embedding_text(memory)
        )

        if (
            self.embedding_dimensions
            and len(vector) != self.embedding_dimensions
        ):
            raise ValueError(
                f"Embedding has {len(vector)} dimensions, expected "
                f"{self.embedding_dimensions}."
            )

        index_metadata = self._secondary_metadata(memory)
        metadata = {
            "memory_id": memory_id,
            "user_id": memory["user_id"],
            "status": memory.get("status", "active"),
            "memory_type": memory.get("memory_type", ""),
            "category": memory.get("category", ""),
            "confidence": float(memory.get("confidence", 0.0)),
            "importance": float(memory.get("importance", 0.0)),
            "stability": memory.get("stability", "unknown"),
            "reusability": memory.get("reusability", "low"),
            "revision": int(memory.get("revision", 1)),
            "fingerprint": memory.get("fingerprint", ""),
            "timespan_start": self._metadata_value(
                (memory.get("timespan") or {}).get("start")
            ),
            "timespan_end": self._metadata_value(
                (memory.get("timespan") or {}).get("end")
            ),
            "valid_from": self._metadata_datetime(
                (memory.get("validity") or {}).get("valid_from")
            ),
            "valid_until": self._metadata_datetime(
                (memory.get("validity") or {}).get("valid_until")
            ),
            "is_current": (memory.get("validity") or {}).get(
                "is_current", True
            ),
            "source_timestamp": self._metadata_datetime(
                (memory.get("source") or {}).get("timestamp")
            ),
            "source_speaker": (memory.get("source") or {}).get("speaker"),
            "source_type": (memory.get("source") or {}).get("source_type"),
            "typed_details_json": json.dumps(
                {
                    key: memory[key]
                    for key in (
                        "episodic_details",
                        "semantic_details",
                        "procedural_details",
                    )
                    if memory.get(key) is not None
                },
                sort_keys=True,
                separators=(",", ":"),
                default=self._json_default,
            ),
            "metadata_json": json.dumps(
                index_metadata,
                sort_keys=True,
                separators=(",", ":"),
                default=self._json_default,
            ),
        }
        metadata = {
            key: value for key, value in metadata.items() if value is not None
        }

        self.pinecone.upsert(
            vectors=[{
                "id": memory_id,
                "values": vector,
                "metadata": metadata,
            }],
            namespace=namespace,
        )

        if not self._verify_pinecone_vector(memory_id, namespace):
            raise RuntimeError(
                f"Pinecone verification failed: memory {memory_id} was not found"
            )

    @staticmethod
    def _metadata_datetime(value):
        return value.isoformat() if hasattr(value, "isoformat") else value

    @classmethod
    def _metadata_value(cls, value):
        return cls._metadata_datetime(value) if value is not None else None

    @staticmethod
    def _json_default(value):
        if hasattr(value, "isoformat"):
            return value.isoformat()
        raise TypeError(
            f"Unsupported metadata value for index serialization: {type(value).__name__}"
        )

    @staticmethod
    def _secondary_metadata(memory: dict) -> dict:
        metadata = memory.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise TypeError("Memory metadata must be a dictionary.")
        return {
            key: value
            for key, value in metadata.items()
            if key != "memory_type_history"
        }

    # --------------------------------------------------------
    # Neo4j
    # --------------------------------------------------------

    def ensure_graph_schema(self):
        """Create the uniqueness constraints (idempotent)."""
        if self.neo4j is None:
            return

        with self.neo4j.session() as session:
            for statement in GRAPH_SCHEMA:
                session.run(statement).consume()

    @classmethod
    def _graph_params(cls, memory: dict) -> dict:
        entities: dict[str, dict] = {}

        def add_entity(name: str, entity_type: str = ""):
            name = name.strip()

            if not name:
                return

            key = name.lower()
            current = entities.setdefault(
                key, {"key": key, "name": name, "type": ""}
            )

            if entity_type:
                current["type"] = entity_type

        for entity in memory.get("entities", []):
            add_entity(str(entity.get("name", "")), str(entity.get("type", "")))

        relationships = []

        for rel in memory.get("relationships", []):
            subject, predicate, obj = (
                str(rel.get(field, "")).strip()
                for field in ("subject", "predicate", "object")
            )

            if not (subject and predicate and obj):
                continue

            predicate = normalize_relationship_predicate(predicate)

            # Every entity a memory touches is linked by MENTIONS, so
            # cleanup can always find its relationships.
            add_entity(subject)
            add_entity(obj)

            relationships.append({
                "subject_key": subject.lower(),
                "object_key": obj.lower(),
                "predicate": predicate,
            })

        # Materialize validated metadata dependencies as graph edges as well.
        # MongoDB retains the canonical dependent -> dependency mapping; this
        # edge is a derived Neo4j representation scoped to this memory.
        metadata = memory.get("metadata") or {}
        dependencies = metadata.get("depends_on", {}) if isinstance(metadata, dict) else {}
        if isinstance(dependencies, dict):
            existing_edges = {
                (item["subject_key"], item["predicate"], item["object_key"])
                for item in relationships
            }
            for dependent, dependency in dependencies.items():
                if not isinstance(dependent, str) or not isinstance(dependency, str):
                    continue
                subject = dependent.strip()
                obj = dependency.strip()
                if not subject or not obj:
                    continue
                add_entity(subject)
                add_entity(obj)
                edge = (subject.lower(), "DEPENDS_ON", obj.lower())
                if edge in existing_edges:
                    continue
                relationships.append({
                    "subject_key": edge[0],
                    "predicate": edge[1],
                    "object_key": edge[2],
                })
                existing_edges.add(edge)

        updated_at = memory.get("updated_at")
        timespan = memory.get("timespan") or {}
        source = memory.get("source") or {}
        episodic = memory.get("episodic_details")
        procedural = memory.get("procedural_details")
        typed = None
        if isinstance(episodic, dict):
            typed = {
                "kind": "episodic",
                # Stable event identity is shared by all observations of the
                # same event. Action nodes remain memory-scoped below so
                # conflicting versions retain their own provenance.
                "event_key": str(episodic.get("event_id") or memory["memory_id"]),
                "event_id": episodic.get("event_id"),
                "location": episodic.get("location"),
                "outcome": episodic.get("outcome"),
                "context": episodic.get("context"),
                "participants": [
                    str(value).strip().lower()
                    for value in episodic.get("participants", [])
                    if str(value).strip()
                ],
                "actions": [
                    dict(action)
                    for action in episodic.get("actions", [])
                    if isinstance(action, dict)
                ],
            }
        elif isinstance(procedural, dict):
            # The procedure node is shared across observations/versions;
            # step nodes remain memory-scoped to preserve historical versions.
            procedure_key = str(
                procedural.get("procedure_id") or memory["memory_id"]
            )
            typed = {
                "kind": "procedural",
                "procedure_key": procedure_key,
                "procedure_id": procedural.get("procedure_id"),
                "name": procedural.get("name"),
                "purpose": procedural.get("purpose"),
                "status": procedural.get("status", "unknown"),
                "version": procedural.get("version") or 1,
                "steps": [
                    dict(step)
                    for step in procedural.get("steps", [])
                    if isinstance(step, dict)
                ],
            }
        typed_details = {
            key: memory[key]
            for key in (
                "episodic_details",
                "semantic_details",
                "procedural_details",
            )
            if memory.get(key) is not None
        }

        return {
            "user_id": memory["user_id"],
            "memory_id": memory["memory_id"],
            "status": memory.get("status", "active"),
            "memory_type": memory.get("memory_type", ""),
            "category": memory.get("category", ""),
            "importance": float(memory.get("importance", 0.0)),
            "confidence": float(memory.get("confidence", 0.0)),
            "stability": memory.get("stability", "unknown"),
            "reusability": memory.get("reusability", "low"),
            "revision": int(memory.get("revision", 1)),
            "fingerprint": memory.get("fingerprint", ""),
            "timespan_start": timespan.get("start"),
            "timespan_end": timespan.get("end"),
            "valid_from": (memory.get("validity") or {}).get("valid_from"),
            "valid_until": (memory.get("validity") or {}).get("valid_until"),
            "is_current": (memory.get("validity") or {}).get("is_current", True),
            "source_timestamp": cls._metadata_datetime(
                source.get("timestamp")
            ),
            "source_speaker": source.get("speaker"),
            "source_type": source.get("source_type"),
            "metadata_json": json.dumps(
                cls._secondary_metadata(memory),
                sort_keys=True,
                separators=(",", ":"),
                default=cls._json_default,
            ),
            "typed_details_json": json.dumps(
                typed_details,
                sort_keys=True,
                separators=(",", ":"),
                default=cls._json_default,
            ),
            "updated_at": updated_at.isoformat() if updated_at else None,
            "entities": list(entities.values()),
            "relationships": relationships,
            "typed": typed,
        }

    @staticmethod
    def _graph_upsert(tx, params: dict):
        scope = {
            "user_id": params["user_id"],
            "memory_id": params["memory_id"],
        }

        upserted = tx.run(Q_UPSERT_MEMORY, **params).single()
        if upserted is None:
            return

        tx.run(Q_REMOVE_RELATIONSHIPS, **scope).consume()
        tx.run(
            Q_DELETE_ORPHAN_TYPED_NODES,
            user_id=params["user_id"],
        ).consume()

        if params["entities"]:
            tx.run(
                Q_LINK_ENTITIES, **scope, entities=params["entities"]
            ).consume()

        typed = params.get("typed")
        if typed and typed["kind"] == "episodic":
            tx.run(
                Q_LINK_EVENT,
                **scope,
                event_key=typed["event_key"],
                event_id=typed["event_id"],
                location=typed["location"],
                outcome=typed["outcome"],
                context=typed["context"],
                timespan_start=params["timespan_start"],
                timespan_end=params["timespan_end"],
            ).consume()
            for action in typed["actions"]:
                tx.run(
                    Q_LINK_EVENT_ACTION,
                    **scope,
                    event_key=typed["event_key"],
                    order=action["order"],
                    action=action["action"],
                    actor=action.get("actor"),
                    event_time=action.get("event_time"),
                ).consume()
            for participant_key in typed["participants"]:
                tx.run(
                    Q_LINK_EVENT_PARTICIPANT,
                    **scope,
                    event_key=typed["event_key"],
                    participant_key=participant_key,
                ).consume()
        elif typed and typed["kind"] == "procedural":
            tx.run(
                Q_LINK_PROCEDURE,
                **scope,
                procedure_key=typed["procedure_key"],
                procedure_id=typed["procedure_id"],
                name=typed["name"],
                purpose=typed["purpose"],
                status=typed["status"],
                version=typed["version"],
            ).consume()
            previous_order = None
            for step in typed["steps"]:
                step_order = step["order"]
                tx.run(
                    Q_LINK_PROCEDURE_STEP,
                    **scope,
                    procedure_key=typed["procedure_key"],
                    order=step_order,
                    action=step["action"],
                    condition=step.get("condition"),
                    expected_output=step.get("expected_output"),
                    failure_handling=step.get("failure_handling"),
                    alternatives_json=json.dumps(
                        step.get("alternatives") or [],
                        sort_keys=True,
                        separators=(",", ":"),
                        default=OutboxWorker._json_default,
                    ),
                ).consume()
                if previous_order is not None:
                    tx.run(
                        Q_LINK_NEXT_PROCEDURE_STEP,
                        **scope,
                        procedure_key=typed["procedure_key"],
                        previous_order=previous_order,
                        order=step_order,
                    ).consume()
                previous_order = step_order

        for relationship in params["relationships"]:
            predicate = relationship["predicate"]
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", predicate):
                raise ValueError(f"Invalid relationship predicate: {predicate!r}")

            query = f"""
            MATCH (s:Entity {{user_id: $user_id, key: $subject_key}})
            MATCH (o:Entity {{user_id: $user_id, key: $object_key}})
            MERGE (s)-[r:`{predicate}` {{
                user_id: $user_id,
                memory_id: $memory_id
            }}]->(o)
            SET r.predicate = $predicate
            """
            tx.run(
                query,
                **scope,
                subject_key=relationship["subject_key"],
                object_key=relationship["object_key"],
                predicate=predicate,
            ).consume()

    @staticmethod
    def _graph_delete(tx, user_id: str, memory_id: str):
        scope = {"user_id": user_id, "memory_id": memory_id}

        tx.run(Q_REMOVE_RELATIONSHIPS, **scope).consume()

        record = tx.run(Q_DELETE_MEMORY, **scope).single()
        keys = record["keys"] if record else []

        if keys:
            tx.run(
                Q_DELETE_ORPHAN_ENTITIES, user_id=user_id, keys=keys
            ).consume()
        tx.run(
            Q_DELETE_ORPHAN_TYPED_NODES,
            user_id=user_id,
        ).consume()

    def _sync_neo4j(self, row: dict, memory: dict | None):
        user_id = row["user_id"]
        memory_id = row["memory_id"]

        deleting = memory is None or memory.get("status") not in {"active", "superseded"}

        if deleting:
            def work(tx):
                self._graph_delete(tx, user_id, memory_id)
        else:
            params = self._graph_params(memory)

            def work(tx):
                self._graph_upsert(tx, params)

        with self.neo4j.session() as session:
            write = getattr(session, "execute_write", None) or getattr(
                session, "write_transaction"
            )
            write(work)  # may be re-run on transient errors: idempotent

    # --------------------------------------------------------
    # Main loop
    # --------------------------------------------------------

    @staticmethod
    def _same_memory_revision(
        left: dict | None,
        right: dict | None,
    ) -> bool:
        if left is None or right is None:
            return left is right
        return all(
            left.get(key) == right.get(key)
            for key in ("revision", "status", "fingerprint", "content")
        )

    def _sync_until_current(self, target: str, row: dict) -> None:
        memory = self.engine.memories.find_one({
            "user_id": row["user_id"],
            "memory_id": row["memory_id"],
        })
        for _ in range(MAX_STALE_SYNC_RETRIES):
            row["memory_revision"] = memory.get("revision") if memory else None
            if target == "pinecone":
                self._sync_pinecone(row, memory)
            else:
                self._sync_neo4j(row, memory)
            latest = self.engine.memories.find_one({
                "user_id": row["user_id"],
                "memory_id": row["memory_id"],
            })
            if self._same_memory_revision(memory, latest):
                return
            memory = latest
        raise RuntimeError(
            "MongoDB memory kept changing during synchronization; retrying "
            "the outbox event"
        )

    def process_one(self, target: str) -> bool:
        """Process one row for a target. False when nothing was eligible."""
        row = self._claim(target)

        if row is None:
            return False

        started = time.monotonic()

        try:
            self._sync_until_current(target, row)

        except Exception as exc:
            self._fail(target, row, exc)

        else:
            if self._complete(target, row):
                logger.info(
                    "%s synced memory_id=%s op=%s ms=%d",
                    target, row["memory_id"], row["operation"],
                    (time.monotonic() - started) * 1000,
                )

        return True

    def run_forever(self):
        recovery = self.engine.recover_incomplete_operations()
        if recovery["recovered"] or recovery["failed"]:
            logger.info(
                "Startup mutation recovery: recovered=%d failed=%d",
                recovery["recovered"],
                recovery["failed"],
            )
        if not self.targets:
            logger.warning(
                "No sync targets configured (set PINECONE_* and/or NEO4J_*)."
            )
            return

        self.ensure_graph_schema()

        logger.info("Outbox worker started, targets=%s", self.targets)
        threads: list[threading.Thread] = []

        def target_loop(target: str) -> None:
            while not self.stop.is_set():
                did_work = False

                try:
                    did_work = self.process_one(target)
                except Exception:
                    logger.exception("Outbox processing failed for target=%s", target)
                    self.stop.wait(self.idle_seconds * 5)

                if not did_work:
                    self.stop.wait(self.idle_seconds)

        for target in self.targets:
            thread = threading.Thread(
                name=f"outbox-{target}",
                target=target_loop,
                args=(target,),
                daemon=True,
            )
            thread.start()
            threads.append(thread)

        for thread in threads:
            thread.join()

        logger.info("Outbox worker stopped.")

    def retry_failed(self) -> int:
        """Requeue rows that exhausted their retries."""
        total = 0

        for target in self.targets:
            result = self.engine.outbox.update_many(
                {f"{target}.status": "failed"},
                {"$set": {
                    f"{target}.status": "pending",
                    f"{target}.attempts": 0,
                    f"{target}.error": None,
                    f"{target}.next_attempt_at": None,
                    f"{target}.locked_until": None,
                }},
            )

            total += result.matched_count

        return total


# ============================================================
# ENTRYPOINT
# ============================================================

def build_worker(stop_event: threading.Event | None = None) -> OutboxWorker:
    settings: Settings = get_settings()

    return OutboxWorker(
        get_engine(),
        pinecone_index=get_pinecone_index(),
        neo4j_driver=get_neo4j_driver(),
        embed=get_embedder(),
        embedding_dimensions=settings.embedding_dimensions,
        lease_seconds=settings.worker_lease_seconds,
        max_attempts=settings.worker_max_attempts,
        backoff_base=settings.worker_backoff_base,
        backoff_cap=settings.worker_backoff_cap,
        idle_seconds=settings.worker_idle_seconds,
        stop_event=stop_event,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="instant_memory outbox worker")
    parser.add_argument("--backfill", action="store_true",
                        help="queue all MongoDB memories for reconciliation, then exit")
    parser.add_argument("--user-id", help="limit --backfill to one user")
    parser.add_argument("--retry-failed", action="store_true",
                        help="requeue rows that exhausted their retries, then exit")
    parser.add_argument("--stats", action="store_true",
                        help="print backlog numbers, then exit")
    args = parser.parse_args(argv)

    settings = get_settings()

    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    stop = threading.Event()

    try:
        if args.stats:
            print(json.dumps(outbox_stats(), indent=2, default=str))
            return 0

        if args.backfill:
            queued = get_engine().reindex_all(user_id=args.user_id)
            logger.info("Queued %d memories for sync.", queued)
            return 0

        worker = build_worker(stop)

        if args.retry_failed:
            logger.info("Requeued %d failed rows.", worker.retry_failed())
            return 0

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())

        worker.run_forever()
        return 0

    finally:
        close_all()


if __name__ == "__main__":
    raise SystemExit(main())