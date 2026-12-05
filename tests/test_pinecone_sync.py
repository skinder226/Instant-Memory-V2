import json
from datetime import datetime, timezone

from instant_memory.outbox_worker import OutboxWorker


class _Pinecone:
    def __init__(self):
        self.payload = None

    def upsert(self, *, vectors, namespace):
        self.payload = {"vectors": vectors, "namespace": namespace}

    def fetch(self, *, ids, namespace):
        self.fetch_namespace = namespace
        return {"vectors": {ids[0]: {}}}


def test_pinecone_metadata_omits_null_validity_values():
    pinecone = _Pinecone()
    worker = OutboxWorker(
        object(),
        pinecone_index=pinecone,
        embed=lambda text: [float(len(text)), 0.2],
    )
    memory = {
        "memory_id": "memory-1",
        "user_id": "test-user",
        "content": "A test memory.",
        "summary": "A test memory.",
        "status": "active",
        "memory_type": "semantic",
        "category": "Test",
        "confidence": 0.91,
        "importance": 0.72,
        "stability": "changing",
        "reusability": "high",
        "revision": 3,
        "fingerprint": "fingerprint-3",
        "timespan": {"start": "2022", "end": "present"},
        "source": {
            "speaker": "user",
            "timestamp": datetime(2026, 11, 27, tzinfo=timezone.utc),
            "source_type": "conversation",
        },
        "metadata": {
            "fact_key": "user|works_at",
            "tags": ["employment"],
            "memory_type_history": [{"revision": 1}],
        },
        "semantic_details": {
            "assertion_status": "explicit",
            "supporting_evidence": ["The source statement."],
        },
        "validity": {
            "valid_from": datetime(2026, 11, 26, tzinfo=timezone.utc),
            "valid_until": None,
            "is_current": True,
        },
    }

    worker._sync_pinecone(
        {"memory_id": "memory-1", "user_id": "test-user", "operation": "upsert"},
        memory,
    )

    metadata = pinecone.payload["vectors"][0]["metadata"]
    assert pinecone.payload["namespace"] == "test-user"
    assert pinecone.fetch_namespace == "test-user"
    assert "valid_until" not in metadata
    assert metadata["valid_from"] == "2026-11-26T00:00:00+00:00"
    assert metadata["confidence"] == 0.91
    assert metadata["importance"] == 0.72
    assert metadata["stability"] == "changing"
    assert metadata["reusability"] == "high"
    assert metadata["revision"] == 3
    assert metadata["fingerprint"] == "fingerprint-3"
    assert metadata["timespan_start"] == "2022"
    assert metadata["timespan_end"] == "present"
    assert metadata["source_timestamp"] == "2026-11-27T00:00:00+00:00"
    assert metadata["source_speaker"] == "user"
    assert metadata["source_type"] == "conversation"
    serialized_metadata = json.loads(metadata["metadata_json"])
    assert serialized_metadata == {
        "fact_key": "user|works_at",
        "tags": ["employment"],
    }
    assert "memory_type_history" not in serialized_metadata
    assert json.loads(metadata["typed_details_json"]) == {
        "semantic_details": {
            "assertion_status": "explicit",
            "supporting_evidence": ["The source statement."],
        }
    }
    assert all(value is not None for value in metadata.values())
