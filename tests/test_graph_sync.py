import json
from datetime import datetime, timezone

from instant_memory.outbox_worker import (
    OutboxWorker,
    Q_LINK_EVENT,
    Q_LINK_EVENT_ACTION,
    Q_LINK_PROCEDURE,
    Q_LINK_PROCEDURE_STEP,
    Q_LINK_NEXT_PROCEDURE_STEP,
    Q_LINK_MEMORY_OWNER,
    Q_UPSERT_MEMORY,
)


def test_graph_projection_preserves_current_lifecycle_fields():
    source_timestamp = datetime(2026, 11, 27, tzinfo=timezone.utc)
    memory = {
        "user_id": "test-user",
        "memory_id": "memory-1",
        "status": "active",
        "memory_type": "personal",
        "category": "Employment",
        "confidence": 0.91,
        "importance": 0.72,
        "stability": "changing",
        "reusability": "high",
        "revision": 3,
        "fingerprint": "fingerprint-3",
        "timespan": {"start": "2022", "end": "present"},
        "validity": {
            "valid_from": datetime(2026, 11, 26, tzinfo=timezone.utc),
            "valid_until": None,
            "is_current": True,
        },
        "source": {
            "speaker": "user",
            "timestamp": source_timestamp,
            "source_type": "conversation",
        },
        "metadata": {
            "fact_key": "user|works_at",
            "tags": ["employment"],
            "memory_type_history": [{"revision": 1}],
        },
        "updated_at": source_timestamp,
        "entities": [],
        "relationships": [],
    }

    params = OutboxWorker._graph_params(memory)

    assert params["confidence"] == 0.91
    assert params["importance"] == 0.72
    assert params["stability"] == "changing"
    assert params["reusability"] == "high"
    assert params["revision"] == 3
    assert params["fingerprint"] == "fingerprint-3"
    assert params["timespan_start"] == "2022"
    assert params["timespan_end"] == "present"
    assert params["source_timestamp"] == source_timestamp.isoformat()
    assert params["source_speaker"] == "user"
    assert params["source_type"] == "conversation"
    serialized_metadata = json.loads(params["metadata_json"])
    assert serialized_metadata == {
        "fact_key": "user|works_at",
        "tags": ["employment"],
    }
    assert json.loads(params["typed_details_json"]) == {}
    assert "m.stability = $stability" in Q_UPSERT_MEMORY
    assert "m.timespan_start = $timespan_start" in Q_UPSERT_MEMORY
    assert "m.source_timestamp = $source_timestamp" in Q_UPSERT_MEMORY
    assert "m.metadata_json = $metadata_json" in Q_UPSERT_MEMORY
    assert "m.typed_details_json = $typed_details_json" in Q_UPSERT_MEMORY
    assert "MERGE (u:User {user_id: $user_id})" in Q_LINK_MEMORY_OWNER
    assert "MERGE (u)-[:OWNS]->(m)" in Q_LINK_MEMORY_OWNER


def test_graph_upsert_links_memory_to_owning_user():
    class _Result:
        def single(self):
            return {"revision": 1}

        def consume(self):
            return None

    class _Transaction:
        def __init__(self):
            self.queries = []

        def run(self, query, **params):
            self.queries.append((query, params))
            return _Result()

    transaction = _Transaction()
    OutboxWorker._graph_upsert(transaction, {
        "user_id": "owner-123",
        "memory_id": "memory-owned",
        "revision": 1,
        "entities": [],
        "relationships": [],
        "typed": None,
    })

    owner_writes = [
        params for query, params in transaction.queries
        if query == Q_LINK_MEMORY_OWNER
    ]
    assert owner_writes == [{
        "user_id": "owner-123",
        "memory_id": "memory-owned",
    }]


def test_graph_upsert_is_guarded_against_stale_memory_revisions():
    class _Result:
        def single(self):
            return None

    class _Transaction:
        def __init__(self):
            self.queries = []
            self.params = []

        def run(self, query, **params):
            self.queries.append(query)
            self.params.append(params)
            return _Result()

    transaction = _Transaction()

    OutboxWorker._graph_upsert(transaction, {
        "user_id": "test-user",
        "memory_id": "memory-1",
        "revision": 2,
    })

    assert "WHERE coalesce(m.revision, 0) <= $revision" in Q_UPSERT_MEMORY
    assert transaction.queries == [Q_UPSERT_MEMORY]
    assert transaction.params[0]["revision"] == 2


def test_episodic_graph_projection_preserves_ordered_actions_and_participants():
    params = OutboxWorker._graph_params({
        "user_id": "test-user",
        "memory_id": "event-memory",
        "memory_type": "episodic",
        "timespan": {"start": "2025-01-01", "end": "2025-01-01"},
        "episodic_details": {
            "event_id": "meeting-1",
            "participants": ["User"],
            "location": "Seattle",
            "actions": [
                {"order": 1, "action": "Arrived", "actor": "User"},
                {"order": 2, "action": "Presented", "actor": "User"},
            ],
        },
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Seattle", "type": "Location"},
        ],
        "relationships": [],
    })

    assert params["typed"]["kind"] == "episodic"
    assert params["typed"]["event_key"] == "meeting-1"
    assert [action["order"] for action in params["typed"]["actions"]] == [1, 2]
    assert params["typed"]["participants"] == ["user"]
    assert json.loads(params["typed_details_json"])["episodic_details"][
        "event_id"
    ] == "meeting-1"


def test_procedural_graph_projection_has_ordered_step_structure():
    params = OutboxWorker._graph_params({
        "user_id": "test-user",
        "memory_id": "procedure-memory",
        "memory_type": "procedural",
        "procedural_details": {
            "procedure_id": "release",
            "name": "Release",
            "purpose": "Deploy a release",
            "status": "followed",
            "version": 2,
            "steps": [
                {"order": 1, "action": "Build"},
                {"order": 2, "action": "Deploy"},
            ],
        },
        "entities": [],
        "relationships": [],
    })

    assert params["typed"]["kind"] == "procedural"
    assert params["typed"]["procedure_key"] == "release"
    assert [step["order"] for step in params["typed"]["steps"]] == [1, 2]


def test_graph_upsert_writes_typed_event_and_ordered_actions():
    class _Result:
        def single(self):
            return {"revision": 1}

        def consume(self):
            return None

    class _Transaction:
        def __init__(self):
            self.queries = []
            self.params = []

        def run(self, query, **params):
            self.queries.append(query)
            self.params.append(params)
            return _Result()

    transaction = _Transaction()
    params = OutboxWorker._graph_params({
        "user_id": "test-user",
        "memory_id": "event-memory",
        "memory_type": "episodic",
        "timespan": {"start": "2025", "end": "2025"},
        "episodic_details": {
            "event_id": "meeting-1",
            "participants": ["User"],
            "actions": [
                {"order": 1, "action": "Arrived"},
                {"order": 2, "action": "Presented"},
            ],
        },
        "entities": [{"name": "User", "type": "Person"}],
        "relationships": [],
    })

    OutboxWorker._graph_upsert(transaction, params)

    assert Q_LINK_EVENT in transaction.queries
    assert transaction.queries.count(Q_LINK_EVENT_ACTION) == 2
    assert [
        row["order"] for query, row in zip(
            transaction.queries,
            transaction.params,
        )
        if query == Q_LINK_EVENT_ACTION
    ] == [1, 2]


def test_graph_upsert_writes_ordered_procedure_steps_and_next_edges():
    class _Result:
        def single(self):
            return {"revision": 1}

        def consume(self):
            return None

    class _Transaction:
        def __init__(self):
            self.queries = []
            self.params = []

        def run(self, query, **params):
            self.queries.append(query)
            self.params.append(params)
            return _Result()

    transaction = _Transaction()
    params = OutboxWorker._graph_params({
        "user_id": "test-user",
        "memory_id": "procedure-memory",
        "memory_type": "procedural",
        "procedural_details": {
            "procedure_id": "release",
            "name": "Release",
            "purpose": "Deploy",
            "status": "followed",
            "steps": [
                {"order": 1, "action": "Build"},
                {"order": 2, "action": "Deploy"},
            ],
        },
        "entities": [],
        "relationships": [],
    })

    OutboxWorker._graph_upsert(transaction, params)

    assert Q_LINK_PROCEDURE in transaction.queries
    assert transaction.queries.count(Q_LINK_PROCEDURE_STEP) == 2
    assert transaction.queries.count(Q_LINK_NEXT_PROCEDURE_STEP) == 1


def test_same_event_and_procedure_ids_share_parent_graph_keys():
    event_base = {
        "user_id": "test-user",
        "memory_type": "episodic",
        "timespan": {"start": "2025-03-14", "end": "2025-03-14"},
        "episodic_details": {
            "event_id": "meeting-1",
            "participants": ["User"],
            "actions": [{"order": 1, "action": "Attended"}],
        },
        "entities": [{"name": "User", "type": "Person"}],
        "relationships": [],
    }
    event_a = OutboxWorker._graph_params({**event_base, "memory_id": "event-a"})
    event_b = OutboxWorker._graph_params({**event_base, "memory_id": "event-b"})
    assert event_a["typed"]["event_key"] == event_b["typed"]["event_key"] == "meeting-1"

    procedure_base = {
        "user_id": "test-user",
        "memory_type": "procedural",
        "procedural_details": {
            "procedure_id": "release",
            "name": "Release",
            "purpose": "Deploy a release",
            "steps": [{"order": 1, "action": "Build"}],
        },
        "entities": [],
        "relationships": [],
    }
    procedure_a = OutboxWorker._graph_params({**procedure_base, "memory_id": "procedure-a"})
    procedure_b = OutboxWorker._graph_params({**procedure_base, "memory_id": "procedure-b"})
    assert procedure_a["typed"]["procedure_key"] == procedure_b["typed"]["procedure_key"] == "release"


def test_typed_graph_step_nodes_keep_memory_version_provenance():
    assert "memory_id: $memory_id, order: $order" in Q_LINK_EVENT_ACTION
    assert "memory_id: $memory_id, order: $order" in Q_LINK_PROCEDURE_STEP
    assert "memory_id: $memory_id, order: $previous_order" in Q_LINK_NEXT_PROCEDURE_STEP
