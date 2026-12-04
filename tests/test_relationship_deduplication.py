from copy import deepcopy
from datetime import datetime, timezone

from instant_memory.deduplication_engine import (
    DeduplicationEngine,
    DeduplicationDecision,
    EvidenceEvaluation,
    MemoryCandidate,
    MutationPlan,
    OperationState,
    _parse_temporal_bound,
    _record,
    normalize_relationship_predicate,
)
from instant_memory.schema import MemorySchema


def _memory(
    memory_id: str,
    content: str,
    category: str,
    predicate: str,
    object_name: str,
) -> MemorySchema:
    return MemorySchema.model_validate({
        "memory_id": memory_id,
        "user_id": "test-user",
        "memory_type": "personal",
        "content": content,
        "summary": content,
        "category": category,
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": object_name, "type": "Organization"},
        ],
        "relationships": [
            {"subject": "User", "predicate": predicate, "object": object_name},
        ],
        "confidence": 0.9,
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
    })


def test_member_of_alias_is_a_typed_graph_relationship():
    assert normalize_relationship_predicate("MEMBEROF") == "MEMBER_OF"
    assert normalize_relationship_predicate("member of") == "MEMBER_OF"


def test_reworded_employment_fact_is_noop_even_with_minor_entity_spelling():
    existing = _memory(
        "existing",
        "The user works at Micrsoft.",
        "Employment",
        "WORKS_AT",
        "Micrsoft",
    )
    incoming = _memory(
        "incoming",
        "The user is a member of the Microsoft team.",
        "Team Membership",
        "MEMBEROF",
        "Microsoft team",
    )
    candidate = _record(existing.model_dump(mode="python"))

    engine = object.__new__(DeduplicationEngine)
    evaluation = engine._evaluate(
        incoming,
        [MemoryCandidate(candidate, source="relationship")],
    )
    decision = engine._decide(incoming, evaluation)

    assert decision.operation == "duplicate"
    assert decision.target_memory_id == "existing"


class _MemoryCollection:
    def __init__(self, rows=()):
        self.rows = [deepcopy(row) for row in rows]

    def find_one(self, query):
        return next(
            (
                row for row in self.rows
                if all(row.get(key) == value for key, value in query.items())
            ),
            None,
        )

    def find(self, query=None, limit=0):
        query = query or {}
        rows = [
            row for row in self.rows
            if all(row.get(key) == value for key, value in query.items())
        ]
        return rows[:limit] if limit else rows

    def insert_one(self, document):
        self.rows.append(deepcopy(document))

    def update_one(self, query, update, **kwargs):
        row = self.find_one(query)
        inserted = row is None
        if inserted and kwargs.get("upsert"):
            row = deepcopy(query)
            self.rows.append(row)
        if row is None:
            return
        for path, value in update.get("$set", {}).items():
            parts = path.split(".")
            target = row
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value
        if inserted:
            for path, value in update.get("$setOnInsert", {}).items():
                row[path] = value
        for path, value in update.get("$inc", {}).items():
            row[path] = row.get(path, 0) + value

    def replace_one(self, query, replacement, upsert=False):
        row = self.find_one(query)
        if row is not None:
            row.clear()
            row.update(deepcopy(replacement))
        elif upsert:
            self.rows.append(deepcopy(replacement))


def test_changed_name_closes_old_validity_and_keeps_new_name_current():
    existing = _memory("existing", "The user's name is Fasil.", "Personal", "HAS_NAME", "Fasil")
    incoming = _memory("incoming", "The user's name is Skinder.", "Personal", "HAS_NAME", "Skinder")
    old_document = existing.model_dump(mode="python")
    old_document.update({
        "revision": 1,
        "status": "active",
        "validity": {
            "valid_from": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "valid_until": None,
            "is_current": True,
        },
    })

    memories = _MemoryCollection([old_document])
    journals = _MemoryCollection()
    outbox = _MemoryCollection()
    operations = _MemoryCollection([{
        "_id": "operation-1",
        "state": "DECIDED",
    }])
    engine = object.__new__(DeduplicationEngine)
    engine.memories = memories
    engine.journals = journals
    engine.outbox = outbox
    engine.operations = operations
    engine.reviews = _MemoryCollection()
    engine.sync_targets = {"pinecone": False, "neo4j": False}

    evaluation = engine._evaluate(
        incoming,
        [MemoryCandidate(_record(old_document), source="relationship")],
    )
    decision = engine._decide(incoming, evaluation)

    assert decision.operation == "supersede"

    result = engine._apply(incoming, decision, "operation-1")

    old_after = memories.find_one({"memory_id": "existing"})
    new_after = memories.find_one({"memory_id": "incoming"})
    assert result["superseded_memory_id"] == "existing"
    assert old_after["status"] == "active"
    assert old_after["validity"]["is_current"] is False
    assert old_after["validity"]["valid_until"] is not None
    assert old_after["revision"] == 2
    assert new_after["validity"]["is_current"] is True
    assert new_after["validity"]["valid_until"] is None
    assert len(outbox.rows) == 2


def test_update_preserves_prior_temporal_and_quality_provenance():
    observed_at = datetime(2026, 2, 1, tzinfo=timezone.utc)
    existing = _memory("existing", "The user's name is Skinder.", "Personal", "HAS_NAME", "Skinder")
    old_document = existing.model_dump(mode="python")
    old_document.update({
        "revision": 3,
        "status": "active",
        "source": {"speaker": "user", "timestamp": observed_at, "source_type": "conversation"},
        "timespan": {"start": "2022", "end": "2023"},
        "validity": {
            "valid_from": observed_at,
            "valid_until": None,
            "is_current": True,
        },
        "metadata": {"custom": "kept", "quality_history": [{"confidence": 0.7}]},
        "provenance_history": [{"source": "earlier"}],
    })
    incoming = _memory("incoming", "The user's name is Skinder, spelled with a K.", "Personal", "HAS_NAME", "Skinder")
    decision = DeduplicationDecision(
        "decision-1",
        "test-user",
        "update",
        ("existing",),
        "existing",
        "updated detail",
        (),
        0.9,
        False,
        True,
        MutationPlan("update", ("existing",), "existing"),
    )
    memories = _MemoryCollection([old_document])
    journals = _MemoryCollection()
    operations = _MemoryCollection([{"_id": "operation-2", "state": "DECIDED"}])
    engine = object.__new__(DeduplicationEngine)
    engine.memories = memories
    engine.journals = journals
    engine.operations = operations
    engine.outbox = _MemoryCollection()
    engine.sync_targets = {"pinecone": False, "neo4j": False}

    engine._apply(incoming, decision, "operation-2")

    updated = memories.find_one({"memory_id": "existing"})
    assert updated["revision"] == 4
    assert updated["timespan"] == {"start": "2022", "end": "2023"}
    assert updated["validity"]["valid_from"] == observed_at
    assert updated["validity"]["is_current"] is True
    assert updated["metadata"]["custom"] == "kept"
    assert [entry["confidence"] for entry in updated["metadata"]["quality_history"]] == [
        0.7,
        0.9,
        0.9203,
    ]
    assert updated["provenance_history"][0] == {"source": "earlier"}
    assert updated["provenance_history"][-1] == updated["source"]
    assert len(updated["provenance_history"]) == 3


def test_temporal_parser_handles_years_months_and_iso_dates():
    assert _parse_temporal_bound("2024", is_end=False).isoformat() == "2024-01-01"
    assert _parse_temporal_bound("2024-02", is_end=True).isoformat() == "2024-02-29"
    assert _parse_temporal_bound("2024-03-15", is_end=False).isoformat() == "2024-03-15"
    assert _parse_temporal_bound("not-a-date", is_end=False) is None


def test_processing_adds_missing_source_timestamp():
    incoming = _memory("incoming", "The user's name is Skinder.", "Personal", "HAS_NAME", "Skinder")
    decision = DeduplicationDecision(
        "decision-1",
        "test-user",
        "new",
        (),
        None,
        "already known",
        (),
        1.0,
        False,
        True,
        MutationPlan("new", (), None),
    )
    operations = _MemoryCollection()
    engine = object.__new__(DeduplicationEngine)
    engine.operations = operations
    engine.journals = _MemoryCollection()
    engine.outbox = _MemoryCollection()
    engine.reviews = _MemoryCollection()
    engine.sync_targets = {"pinecone": False, "neo4j": False}
    engine._complete_if_synchronized = lambda _operation_id: False
    engine._jev_disabled = False
    engine.jev = None
    engine._find_candidates = lambda _memory: ([], [])
    engine._evaluate = lambda _memory, _candidates: EvidenceEvaluation("incoming", ())
    engine._decide = lambda _memory, _evaluation: decision
    captured = []

    def apply(memory, _decision, operation_id):
        captured.append(memory.source.timestamp)
        engine._set_operation_state(operation_id, OperationState.PREPARED)
        engine._set_operation_state(operation_id, OperationState.COMMITTING)
        return {"action": "new"}

    engine._apply = apply

    engine.process(incoming)

    assert captured[0] is not None
