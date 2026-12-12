from copy import deepcopy

import pytest

from instant_memory.deduplication_engine import (
    DeduplicationDecision,
    DeduplicationEngine,
    EvidenceRecord,
    MemoryCandidate,
    MutationPlan,
    Operation,
    _record,
)
from instant_memory.factories.graph_factory import GraphFactory
from instant_memory.factories.memory_factory import MemoryFactory
from instant_memory.memory_type_utils import merge_type_details
from instant_memory.save_mem import (
    deduplicate_extracted_memories,
    save_memory,
)
from instant_memory.schema import MemorySchema


def _memory(memory_id, memory_type, details, *, content=None, status=None):
    content = content or f"A {memory_type} memory."
    entities = []
    relationships = []
    data = {
        "memory_id": memory_id,
        "user_id": "typed-user",
        "memory_type": memory_type,
        "content": content,
        "summary": content,
        "category": memory_type.title(),
        "entities": entities,
        "relationships": relationships,
        "confidence": 0.9,
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
    }
    if memory_type == "episodic":
        entities.extend([
            {"name": "User", "type": "Person"},
            {"name": "Seattle", "type": "Location"},
        ])
        data["episodic_details"] = details
        data["timespan"] = {"start": "2025-01-01", "end": "2025-01-01"}
    elif memory_type == "semantic":
        entities.extend([
            {"name": "Python", "type": "Technology"},
            {"name": "Programming language", "type": "Concept"},
        ])
        relationships.append({
            "subject": "Python",
            "predicate": "IS_A",
            "object": "Programming language",
        })
        data["semantic_details"] = details
    elif memory_type == "procedural":
        data["procedural_details"] = details
    if status:
        data["status"] = status
    return MemorySchema.model_validate(data)


def _decision(incoming, existing):
    engine = object.__new__(DeduplicationEngine)
    candidate = MemoryCandidate(
        _record(existing.model_dump(mode="python")),
        "typed-test",
    )
    evaluation = engine._evaluate(incoming, [candidate])
    return engine._decide(incoming, evaluation)


def _episode(event_id, actions, *, outcome=None):
    return _memory(
        f"episode-{event_id}",
        "episodic",
        {
            "event_id": event_id,
            "participants": ["User"],
            "location": "Seattle",
            "actions": actions,
            "outcome": outcome,
        },
        content="The user attended a project meeting in Seattle.",
    )


def _procedure(steps, *, procedure_id="deployment"):
    return _memory(
        f"procedure-{procedure_id}",
        "procedural",
        {
            "procedure_id": procedure_id,
            "name": "Deploy the service",
            "purpose": "Release a service",
            "status": "followed",
            "version": 1,
            "steps": steps,
        },
        content="The user follows the service deployment procedure.",
    )


def test_ingestion_records_source_evidence_and_recording_time():
    extracted = {
        "memory_type": "episodic",
        "content": "The user attended a project meeting in Seattle.",
        "summary": "The user attended a project meeting.",
        "category": "Event",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Seattle", "type": "Location"},
        ],
        "relationships": [],
        "episodic_details": {
            "event_id": "meeting-1",
            "participants": ["User"],
            "location": "Seattle",
            "actions": [{"order": 1, "action": "Attended the meeting"}],
        },
        "confidence": 0.9,
        "importance": 0.7,
        "stability": "changing",
        "reusability": "medium",
        "source": {"timestamp": None},
    }

    document = MemoryFactory.to_documents(
        [extracted],
        "typed-user",
        "user",
    )[0]

    assert document["source"]["evidence"] is None
    assert document["source"]["timestamp"] is not None
    assert document["source"]["timestamp_inferred"] is True
    assert document["validity"]["valid_from"] is not None
    assert document["episodic_details"]["event_id"] == "meeting-1"


def test_save_pipeline_attaches_exact_input_as_source_evidence(monkeypatch):
    extracted = {
        "memory_type": "semantic",
        "content": "Python is a programming language.",
        "summary": "Python is a programming language.",
        "category": "Technology",
        "entities": [
            {"name": "Python", "type": "Technology"},
            {"name": "Programming language", "type": "Concept"},
        ],
        "relationships": [{
            "subject": "Python",
            "predicate": "IS_A",
            "object": "Programming language",
        }],
        "semantic_details": {"assertion_status": "explicit"},
        "confidence": 0.9,
        "importance": 0.7,
        "stability": "stable",
        "reusability": "high",
    }
    monkeypatch.setattr(
        "instant_memory.save_mem._start_background_sync",
        lambda: None,
    )
    monkeypatch.setattr(
        "instant_memory.save_mem.extract_memories",
        lambda _, *, speaker: [extracted],
    )
    saved = []
    monkeypatch.setattr(
        "instant_memory.save_mem.save_memory_to_engine",
        lambda document: saved.append(document) or {"status": "processed"},
    )

    save_memory("typed-user", "Python is a programming language.")

    assert saved[0]["source"]["evidence"] == (
        "Python is a programming language."
    )


def test_ingestion_rejects_typed_memories_without_required_structure():
    extracted = {
        "memory_type": "procedural",
        "content": "The user deploys the service.",
        "summary": "Deploy the service.",
        "category": "Procedure",
        "confidence": 0.9,
        "importance": 0.7,
        "stability": "changing",
        "reusability": "medium",
    }

    with pytest.raises(ValueError, match="procedural_details"):
        MemoryFactory.to_documents([extracted], "typed-user", "user")


def test_engine_rejects_unstructured_typed_memory_before_database_access():
    extracted = {
        "memory_id": "unstructured-procedure",
        "user_id": "typed-user",
        "memory_type": "procedural",
        "content": "The user deploys the service.",
        "summary": "Deploy the service.",
        "category": "Procedure",
        "confidence": 0.9,
        "importance": 0.7,
        "stability": "changing",
        "reusability": "medium",
    }

    with pytest.raises(ValueError, match="procedural_details"):
        object.__new__(DeduplicationEngine).process(extracted)


def test_batch_deduplication_keeps_distinct_events_but_removes_exact_copy():
    first = {
        "memory_type": "episodic",
        "content": "The user attended a meeting.",
        "category": "Event",
        "episodic_details": {
            "event_id": "event-1",
            "actions": [{"order": 1, "action": "Attended a meeting"}],
        },
    }
    exact_copy = deepcopy(first)
    other_event = deepcopy(first)
    other_event["episodic_details"]["event_id"] = "event-2"

    result = deduplicate_extracted_memories(
        [first, exact_copy, other_event]
    )

    assert result == [first, other_event]


def test_distinct_episodic_event_ids_are_not_merged():
    decision = _decision(
        _episode("event-new", [{"order": 1, "action": "Arrived"}]),
        _episode("event-old", [{"order": 1, "action": "Arrived"}]),
    )

    assert decision.operation == "new"
    assert decision.target_memory_id is None


def test_same_event_extension_merges_ordered_actions():
    decision = _decision(
        _episode(
            "event-1",
            [
                {"order": 1, "action": "Arrived"},
                {"order": 2, "action": "Presented the project"},
            ],
        ),
        _episode("event-1", [{"order": 1, "action": "Arrived"}]),
    )

    assert decision.operation == "merge"
    assert decision.target_memory_id == "episode-event-1"


def test_same_event_conflicting_action_requires_review():
    decision = _decision(
        _episode("event-1", [{"order": 1, "action": "Cancelled the meeting"}]),
        _episode("event-1", [{"order": 1, "action": "Held the meeting"}]),
    )

    assert decision.operation == "needs_review"
    assert decision.target_memory_id == "episode-event-1"


def test_procedure_step_extension_updates_and_conflicting_step_requires_review():
    extension = _decision(
        _procedure([
            {"order": 1, "action": "Build the package"},
            {"order": 2, "action": "Deploy the package"},
        ]),
        _procedure([{"order": 1, "action": "Build the package"}]),
    )
    conflict = _decision(
        _procedure([{"order": 1, "action": "Deploy without tests"}]),
        _procedure([{"order": 1, "action": "Run tests"}]),
    )

    assert extension.operation == "update"
    assert conflict.operation == "needs_review"


def test_semantic_assertion_status_change_is_an_update():
    explicit = _memory(
        "semantic-1",
        "semantic",
        {"assertion_status": "explicit"},
        content="Python is a programming language.",
    )
    inferred = _memory(
        "semantic-2",
        "semantic",
        {"assertion_status": "inferred"},
        content="Python is a programming language.",
    )

    decision = _decision(inferred, explicit)

    assert decision.operation == "update"
    assert decision.target_memory_id == "semantic-1"


def test_type_mismatch_does_not_modify_candidate():
    episodic = _episode(
        "event-1",
        [{"order": 1, "action": "Attended the meeting"}],
    )
    semantic = _memory(
        "semantic-1",
        "semantic",
        {"assertion_status": "explicit"},
        content=episodic.content,
    )

    decision = _decision(episodic, semantic)

    assert decision.operation == "new"
    assert decision.target_memory_id is None


def test_typed_graph_factory_preserves_event_and_procedure_order():
    procedure = _procedure([
        {"order": 1, "action": "Build"},
        {"order": 2, "action": "Deploy"},
    ]).model_dump(mode="python")

    graph = GraphFactory.create(procedure)

    assert [node["order"] for node in graph["typed_nodes"]
            if node["label"] == "ProcedureStep"] == [1, 2]
    assert [
        item["type"] for item in graph["typed_relationships"]
    ] == ["DESCRIBES_PROCEDURE", "HAS_STEP", "HAS_STEP"]


def test_procedural_merge_keeps_longer_ordered_step_sequence():
    previous = _procedure([
        {
            "order": 1,
            "action": "Build",
            "expected_output": "A package",
        },
    ]).model_dump()
    incoming = _procedure([
        {"order": 1, "action": "Build"},
        {"order": 2, "action": "Deploy"},
    ]).model_dump()
    merged = merge_type_details(
        "procedural",
        previous,
        incoming,
    )

    assert [step["order"] for step in merged["steps"]] == [1, 2]
    assert merged["steps"][0]["expected_output"] == "A package"
    assert merged["version"] == 2


class _MemoryCollection:
    def __init__(self, rows=()):
        self.rows = [deepcopy(row) for row in rows]

    @staticmethod
    def _value(row, path):
        value = row
        for part in path.split("."):
            if not isinstance(value, dict):
                return None
            value = value.get(part)
        return value

    def find_one(self, query):
        return deepcopy(next(
            (
                row for row in self.rows
                if all(
                    self._value(row, key) == value
                    for key, value in query.items()
                )
            ),
            None,
        ))

    def insert_one(self, document):
        self.rows.append(deepcopy(document))

    def update_one(self, query, update, *, upsert=False):
        row = next(
            (
                item for item in self.rows
                if all(
                    self._value(item, key) == value
                    for key, value in query.items()
                )
            ),
            None,
        )
        if row is None and upsert:
            row = deepcopy(query)
            self.rows.append(row)
        if row is None:
            return type("Result", (), {"matched_count": 0})()
        for path, value in update.get("$set", {}).items():
            target = row
            parts = path.split(".")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = deepcopy(value)
        for path, value in update.get("$inc", {}).items():
            target = row
            parts = path.split(".")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = target.get(parts[-1], 0) + value
        return type("Result", (), {"matched_count": 1})()

    def replace_one(self, query, replacement):
        for index, row in enumerate(self.rows):
            if all(
                self._value(row, key) == value
                for key, value in query.items()
            ):
                self.rows[index] = deepcopy(replacement)
                return type("Result", (), {"matched_count": 1})()
        return type("Result", (), {"matched_count": 0})()


def test_procedure_update_preserves_prior_typed_revision_and_provenance():
    previous = _procedure([
        {"order": 1, "action": "Build"},
    ]).model_dump(mode="python")
    previous.update({
        "revision": 1,
        "status": "active",
        "fingerprint": "previous-fingerprint",
        "metadata": {"retained": True},
        "provenance_history": [{"speaker": "user", "evidence": "Earlier."}],
    })
    incoming = _procedure([
        {"order": 1, "action": "Build"},
        {"order": 2, "action": "Deploy"},
    ]).model_copy(update={"memory_id": "procedure-incoming"})
    target_id = previous["memory_id"]
    record = EvidenceRecord(
        candidate_id=target_id,
        identity=0.0,
        semantic=0.9,
        structural=1.0,
        temporal=0.5,
        provenance=1.0,
        contradiction=False,
        type_relation="procedure_update",
    )
    decision = DeduplicationDecision(
        decision_id="typed-decision",
        user_id="typed-user",
        operation=Operation.UPDATE.value,
        source_memory_ids=(target_id,),
        target_memory_id=target_id,
        explanation="Procedure steps extended.",
        evidence=(record,),
        confidence=0.9,
        jev_escalated=False,
        reversible=True,
        mutation_plan=MutationPlan(
            Operation.UPDATE.value,
            (target_id,),
            target_id,
        ),
    )
    engine = object.__new__(DeduplicationEngine)
    engine.memories = _MemoryCollection([previous])
    engine.journals = _MemoryCollection()
    engine.operations = _MemoryCollection([{
        "_id": "typed-operation",
        "state": "DECIDED",
        "state_history": [{"state": "DECIDED"}],
    }])
    engine.outbox = _MemoryCollection()

    engine._apply(incoming, decision, "typed-operation")

    updated = engine.memories.find_one({
        "user_id": "typed-user",
        "memory_id": target_id,
    })
    assert [step["order"] for step in updated["procedural_details"]["steps"]] == [
        1,
        2,
    ]
    assert updated["procedural_details"]["version"] == 2
    history = updated["metadata"]["memory_type_history"]
    assert history[0]["details"]["steps"] == [
        {"order": 1, "action": "Build", "condition": None,
         "expected_output": None, "failure_handling": None,
         "alternatives": []}
    ]
    assert history[0]["source"] == previous["source"]
    assert updated["provenance_history"][0]["evidence"] == "Earlier."


def test_positive_and_negative_relationships_for_same_fact_require_review():
    positive = MemorySchema.model_validate({
        "memory_id": "uses-docker",
        "user_id": "typed-user",
        "memory_type": "personal",
        "content": "The user uses Docker.",
        "summary": "The user uses Docker.",
        "category": "Technology Preference",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Docker", "type": "Technology"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "USES",
            "object": "Docker",
        }],
        "confidence": 0.9,
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
    })
    negative = MemorySchema.model_validate({
        "memory_id": "does-not-use-docker",
        "user_id": "typed-user",
        "memory_type": "personal",
        "content": "The user does not use Docker.",
        "summary": "The user does not use Docker.",
        "category": "Technology Preference",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Docker", "type": "Technology"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "DOES_NOT_USE",
            "object": "Docker",
        }],
        "confidence": 0.9,
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
    })

    decision = _decision(negative, positive)

    assert decision.operation == "needs_review"
    assert any(
        evidence.conflict_type == "negation"
        for evidence in decision.evidence
    )
