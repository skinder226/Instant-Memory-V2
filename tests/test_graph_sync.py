import json
from datetime import datetime, timezone

from instant_memory.outbox_worker import OutboxWorker, Q_UPSERT_MEMORY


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
    assert json.loads(params["metadata_json"]) == memory["metadata"]
    assert "m.stability = $stability" in Q_UPSERT_MEMORY
    assert "m.timespan_start = $timespan_start" in Q_UPSERT_MEMORY
    assert "m.source_timestamp = $source_timestamp" in Q_UPSERT_MEMORY
    assert "m.metadata_json = $metadata_json" in Q_UPSERT_MEMORY


def test_graph_upsert_is_guarded_against_stale_memory_revisions():
    class _Result:
        def single(self):
            return None

    class _Transaction:
        def __init__(self):
            self.queries = []

        def run(self, query, **_params):
            self.queries.append(query)
            return _Result()

    transaction = _Transaction()

    OutboxWorker._graph_upsert(transaction, {
        "user_id": "test-user",
        "memory_id": "memory-1",
        "revision": 2,
    })

    assert "WHERE coalesce(m.revision, 0) <= $revision" in Q_UPSERT_MEMORY
    assert transaction.queries == [Q_UPSERT_MEMORY]
