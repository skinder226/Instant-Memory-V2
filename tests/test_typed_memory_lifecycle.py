"""Focused lifecycle checks for episodic, semantic, and procedural memories.

Run with: uv run pytest -v -ra tests/test_typed_memory_lifecycle.py
"""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from instant_memory.deduplication_engine import (
    DeduplicationEngine,
    MemoryCandidate,
    _record,
)
from instant_memory.memory_type_utils import merge_type_details
from instant_memory.schema import MemorySchema


def _typed_memory(
    memory_id: str,
    memory_type: str,
    details: dict,
    *,
    content: str,
) -> MemorySchema:
    data = {
        "memory_id": memory_id,
        "user_id": "typed-lifecycle-user",
        "memory_type": memory_type,
        "content": content,
        "summary": content,
        "category": memory_type.title(),
        "entities": [],
        "relationships": [],
        "confidence": 0.9,
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
    }
    if memory_type == "episodic":
        data["episodic_details"] = details
        data["timespan"] = {"start": "2025-03-14", "end": "2025-03-14"}
        data["entities"] = [
            {"name": "User", "type": "Person"},
            {"name": "Seattle", "type": "Location"},
        ]
    elif memory_type == "semantic":
        data["semantic_details"] = details
        data["entities"] = [
            {"name": "Python", "type": "Technology"},
            {"name": "Programming language", "type": "Concept"},
        ]
        data["relationships"] = [{
            "subject": "Python",
            "predicate": "IS_A",
            "object": "Programming language",
        }]
    elif memory_type == "procedural":
        data["procedural_details"] = details
    return MemorySchema.model_validate(data)


def _decide(incoming: MemorySchema, existing: MemorySchema):
    engine = object.__new__(DeduplicationEngine)
    candidate = MemoryCandidate(
        _record(existing.model_dump(mode="python")),
        "typed-lifecycle-test",
    )
    evidence = engine._evaluate(incoming, [candidate])
    return engine._decide(incoming, evidence)


def _event(actions: list[dict], *, event_id: str = "review-2025"):
    return _typed_memory(
        f"event-{event_id}",
        "episodic",
        {
            "event_id": event_id,
            "participants": ["User"],
            "location": "Seattle",
            "actions": actions,
        },
        content="The user attended a project review in Seattle.",
    )


def _procedure(steps: list[dict], *, procedure_id: str = "release-service"):
    return _typed_memory(
        f"procedure-{procedure_id}",
        "procedural",
        {
            "procedure_id": procedure_id,
            "name": "Release the service",
            "purpose": "Deploy a service release",
            "status": "followed",
            "version": 1,
            "steps": steps,
        },
        content="The user follows the service release procedure.",
    )


def test_episodic_same_event_extension_merges_ordered_actions():
    decision = _decide(
        _event([
            {"order": 1, "action": "Presented the dashboard"},
            {"order": 2, "action": "Agreed to revise the budget"},
        ]),
        _event([{"order": 1, "action": "Presented the dashboard"}]),
    )

    assert decision.operation == "merge"
    assert decision.target_memory_id == "event-review-2025"


def test_episodic_conflicting_action_is_queued_for_review():
    decision = _decide(
        _event([{"order": 1, "action": "The meeting was cancelled"}]),
        _event([{"order": 1, "action": "The meeting took place"}]),
    )

    assert decision.operation == "needs_review"
    assert decision.target_memory_id == "event-review-2025"


def test_semantic_duplicate_and_assertion_status_update():
    explicit = _typed_memory(
        "semantic-explicit",
        "semantic",
        {"assertion_status": "explicit"},
        content="Python is a programming language.",
    )
    duplicate = _typed_memory(
        "semantic-duplicate",
        "semantic",
        {"assertion_status": "explicit"},
        content="Python is a programming language.",
    )
    unverified = _typed_memory(
        "semantic-unverified",
        "semantic",
        {"assertion_status": "unverified"},
        content="Python is a programming language.",
    )

    duplicate_decision = _decide(duplicate, explicit)
    update_decision = _decide(unverified, explicit)

    assert duplicate_decision.operation == "duplicate"
    assert update_decision.operation == "update"
    assert update_decision.target_memory_id == "semantic-explicit"


def test_procedural_step_extension_updates_but_conflict_requires_review():
    existing = _procedure([
        {"order": 1, "action": "Run the test suite"},
        {"order": 2, "action": "Build the package"},
    ])
    extended = _procedure([
        {"order": 1, "action": "Run the test suite"},
        {"order": 2, "action": "Build the package"},
        {"order": 3, "action": "Deploy to staging"},
    ])
    conflicting = _procedure([
        {"order": 1, "action": "Skip the test suite"},
        {"order": 2, "action": "Build the package"},
    ])

    update_decision = _decide(extended, existing)
    conflict_decision = _decide(conflicting, existing)

    assert update_decision.operation == "update"
    assert update_decision.target_memory_id == existing.memory_id
    assert conflict_decision.operation == "needs_review"
    assert conflict_decision.target_memory_id == existing.memory_id


def test_procedural_merge_preserves_existing_step_metadata_and_order():
    old_details = {
        "procedure_id": "release-service",
        "name": "Release the service",
        "purpose": "Deploy a service release",
        "status": "followed",
        "version": 1,
        "steps": [{
            "order": 1,
            "action": "Build the package",
            "expected_output": "A release package",
        }],
    }
    new_details = {
        **old_details,
        "steps": [
            {"order": 1, "action": "Build the package"},
            {"order": 2, "action": "Deploy to staging"},
        ],
    }

    merged = merge_type_details(
        "procedural",
        {"procedural_details": old_details},
        {"procedural_details": new_details},
    )

    assert [step["order"] for step in merged["steps"]] == [1, 2]
    assert merged["steps"][0]["expected_output"] == "A release package"
    assert merged["version"] == 2


_RECOVERY_CASES = [
    pytest.param(
        "episodic",
        "episodic_details",
        {
            "event_id": "meeting-1",
            "actions": [{"order": 1, "action": "Presented the dashboard"}],
        },
        {
            "event_id": "meeting-1",
            "actions": [
                {"order": 1, "action": "Presented the dashboard"},
                {"order": 2, "action": "Agreed to revise the budget"},
            ],
        },
        id="episodic",
    ),
    pytest.param(
        "semantic",
        "semantic_details",
        {"assertion_status": "explicit"},
        {"assertion_status": "unverified"},
        id="semantic",
    ),
    pytest.param(
        "procedural",
        "procedural_details",
        {
            "procedure_id": "release-service",
            "version": 1,
            "steps": [{"order": 1, "action": "Run tests"}],
        },
        {
            "procedure_id": "release-service",
            "version": 2,
            "steps": [
                {"order": 1, "action": "Run tests"},
                {"order": 2, "action": "Deploy to staging"},
            ],
        },
        id="procedural",
    ),
]


def _path_value(document: dict, path: str):
    value = document
    for part in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


class _Collection:
    def __init__(self, rows=()):
        self.rows = [deepcopy(row) for row in rows]

    def find_one(self, query):
        return deepcopy(next(
            (
                row for row in self.rows
                if all(
                    _path_value(row, key) == value
                    for key, value in query.items()
                )
            ),
            None,
        ))

    def find(self, query=None, **_kwargs):
        query = query or {}
        return [
            deepcopy(row)
            for row in self.rows
            if all(
                _path_value(row, key) == value
                for key, value in query.items()
            )
        ]

    def update_one(self, query, update, *, upsert=False, **_kwargs):
        row = next(
            (
                item for item in self.rows
                if all(
                    _path_value(item, key) == value
                    for key, value in query.items()
                )
            ),
            None,
        )
        inserted = row is None and upsert
        if inserted:
            row = deepcopy(query)
            self.rows.append(row)
        if row is None:
            return SimpleNamespace(matched_count=0)
        for path, value in update.get("$setOnInsert", {}).items():
            if inserted:
                self._set_path(row, path, value)
        for path, value in update.get("$set", {}).items():
            self._set_path(row, path, value)
        for path, value in update.get("$inc", {}).items():
            current = _path_value(row, path) or 0
            self._set_path(row, path, current + value)
        return SimpleNamespace(matched_count=1)

    def replace_one(self, query, replacement, **_kwargs):
        for index, row in enumerate(self.rows):
            if all(
                _path_value(row, key) == value
                for key, value in query.items()
            ):
                self.rows[index] = deepcopy(replacement)
                return SimpleNamespace(matched_count=1)
        return SimpleNamespace(matched_count=0)

    def delete_one(self, query, **_kwargs):
        before = len(self.rows)
        self.rows = [
            row for row in self.rows
            if not all(
                _path_value(row, key) == value
                for key, value in query.items()
            )
        ]
        return SimpleNamespace(deleted_count=before - len(self.rows))

    @staticmethod
    def _set_path(document, path, value):
        parts = path.split(".")
        target = document
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = deepcopy(value)


def _recovery_engine(original: dict, desired: dict, operation_id: str):
    engine = object.__new__(DeduplicationEngine)
    engine.memories = _Collection([deepcopy(original)])
    engine.operations = _Collection([{
        "_id": operation_id,
        "user_id": original["user_id"],
        "state": "RECOVERY_REQUIRED",
        "state_history": [{"state": "RECOVERY_REQUIRED"}],
    }])
    engine.journals = _Collection([{
        "operation_id": operation_id,
        "user_id": original["user_id"],
        "state": "RECOVERY_REQUIRED",
        "changed_memory_ids": [original["memory_id"]],
        "created_memory_ids": [],
        "originals": [deepcopy(original)],
        "desired_documents": [deepcopy(desired)],
        "state_history": [],
    }])
    engine.outbox = _Collection()
    engine.sync_targets = {"pinecone": False, "neo4j": False}
    engine.use_transactions = False
    return engine


@pytest.mark.parametrize(
    ("memory_type", "details_field", "original_details", "desired_details"),
    _RECOVERY_CASES,
)
def test_recovery_resume_replays_typed_details_and_queues_sync(
    memory_type,
    details_field,
    original_details,
    desired_details,
):
    operation_id = f"resume-{memory_type}"
    original = {
        "memory_id": f"memory-{memory_type}",
        "user_id": "typed-lifecycle-user",
        "memory_type": memory_type,
        "content": f"Original {memory_type} memory.",
        "revision": 1,
        "status": "active",
        details_field: deepcopy(original_details),
    }
    desired = {
        **original,
        "revision": 2,
        details_field: deepcopy(desired_details),
        "metadata": {
            "last_deduplication": {"operation_id": operation_id},
        },
    }
    engine = _recovery_engine(original, desired, operation_id)

    result = engine.recover(operation_id, action="resume")

    saved = engine.memories.find_one({
        "user_id": original["user_id"],
        "memory_id": original["memory_id"],
    })
    assert result.recovered is True
    assert saved[details_field] == desired_details
    assert saved["revision"] == 2
    assert engine.outbox.find_one({
        "user_id": original["user_id"],
        "memory_id": original["memory_id"],
    })["operation"] == "upsert"


@pytest.mark.parametrize(
    ("memory_type", "details_field", "original_details", "desired_details"),
    _RECOVERY_CASES,
)
def test_recovery_rollback_restores_previous_typed_details(
    memory_type,
    details_field,
    original_details,
    desired_details,
):
    operation_id = f"rollback-{memory_type}"
    original = {
        "memory_id": f"memory-{memory_type}",
        "user_id": "typed-lifecycle-user",
        "memory_type": memory_type,
        "content": f"Original {memory_type} memory.",
        "revision": 1,
        "status": "active",
        details_field: deepcopy(original_details),
    }
    desired = {
        **original,
        "revision": 2,
        details_field: deepcopy(desired_details),
        "metadata": {
            "last_deduplication": {"operation_id": operation_id},
        },
    }
    engine = _recovery_engine(desired, desired, operation_id)
    engine.journals.rows[0]["originals"] = [deepcopy(original)]

    result = engine.recover(operation_id, action="rollback")

    restored = engine.memories.find_one({
        "user_id": original["user_id"],
        "memory_id": original["memory_id"],
    })
    assert result.recovered is True
    assert restored[details_field] == original_details
    assert restored["revision"] == 3
    assert restored["metadata"]["recovery_rollback"]["operation_id"] == (
        operation_id
    )
    assert engine.outbox.find_one({
        "user_id": original["user_id"],
        "memory_id": original["memory_id"],
    })["operation"] == "upsert"
