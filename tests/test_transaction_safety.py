from copy import deepcopy
from types import SimpleNamespace

import pytest
from pymongo.errors import OperationFailure

from instant_memory.deduplication_engine import (
    DeduplicationDecision,
    DeduplicationEngine,
    MutationPlan,
    Operation,
    OperationState,
    utc_now,
)
from instant_memory.schema import MemorySchema


def _set_path(document, path, value):
    parts = path.split(".")
    target = document
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = deepcopy(value)


def _get_path(document, path):
    value = document
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


class _Collection:
    def __init__(self, rows=(), *, fail_update=False):
        self.rows = [deepcopy(row) for row in rows]
        self.fail_update = fail_update
        self.sessions = []
        self.write_sessions = []

    def _record_session(self, session):
        self.sessions.append(session)

    def find_one(self, query, *, session=None):
        self._record_session(session)
        return deepcopy(next(
            (
                row for row in self.rows
                if all(_get_path(row, key) == value for key, value in query.items())
            ),
            None,
        ))

    def find(self, query=None, *, session=None):
        self._record_session(session)
        query = query or {}
        return [
            deepcopy(row)
            for row in self.rows
            if all(_get_path(row, key) == value for key, value in query.items())
        ]

    def insert_one(self, document, *, session=None):
        self._record_session(session)
        self.write_sessions.append(session)
        self.rows.append(deepcopy(document))

    def update_one(self, query, update, *, upsert=False, session=None):
        self._record_session(session)
        self.write_sessions.append(session)
        if self.fail_update:
            raise RuntimeError("injected Mongo write failure")
        row = next((
            item for item in self.rows
            if all(_get_path(item, key) == value for key, value in query.items())
        ), None)
        inserted = row is None and upsert
        if inserted:
            row = deepcopy(query)
            self.rows.append(row)
        if row is None:
            return SimpleNamespace(matched_count=0)
        for path, value in update.get("$setOnInsert", {}).items():
            if inserted:
                _set_path(row, path, value)
        for path, value in update.get("$set", {}).items():
            _set_path(row, path, value)
        for path, value in update.get("$inc", {}).items():
            _set_path(row, path, (_get_path(row, path) or 0) + value)
        return SimpleNamespace(matched_count=1)

    def replace_one(self, query, replacement, *, session=None):
        self._record_session(session)
        self.write_sessions.append(session)
        for index, row in enumerate(self.rows):
            if all(_get_path(row, key) == value for key, value in query.items()):
                self.rows[index] = deepcopy(replacement)
                return SimpleNamespace(matched_count=1)
        return SimpleNamespace(matched_count=0)


class _Session:
    def __init__(self, collections):
        self.collections = collections
        self.active = False

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def with_transaction(self, callback):
        snapshots = [deepcopy(collection.rows) for collection in self.collections]
        self.active = True
        try:
            return callback(self)
        except Exception:
            for collection, snapshot in zip(self.collections, snapshots):
                collection.rows = snapshot
            raise
        finally:
            self.active = False


class _Client:
    def __init__(self, collections):
        self.collections = collections

    def start_session(self):
        return _Session(self.collections)


def _engine(*, fail_outbox=False):
    operation = {
        "_id": "operation-1",
        "state": OperationState.DECIDED.value,
        "state_history": [
            {"state": OperationState.RECEIVED.value, "at": utc_now()},
            {"state": OperationState.ANALYZING.value, "at": utc_now()},
            {"state": OperationState.DECIDED.value, "at": utc_now()},
        ],
    }
    engine = object.__new__(DeduplicationEngine)
    engine.memories = _Collection()
    engine.journals = _Collection()
    engine.operations = _Collection([operation])
    engine.outbox = _Collection(fail_update=fail_outbox)
    engine.reviews = _Collection()
    engine.review_schedule = _Collection()
    engine.memory_usage_events = _Collection()
    collections = [
        engine.memories,
        engine.journals,
        engine.operations,
        engine.outbox,
        engine.reviews,
        engine.review_schedule,
        engine.memory_usage_events,
    ]
    engine.database = SimpleNamespace(client=_Client(collections))
    engine.use_transactions = True
    engine.sync_targets = {"pinecone": False, "neo4j": False}
    return engine


def _incoming():
    return MemorySchema.model_validate({
        "memory_id": "memory-1",
        "user_id": "transaction-test-user",
        "memory_type": "personal",
        "content": "The user likes Python.",
        "summary": "User likes Python.",
        "category": "Preference",
        "entities": [{"name": "User", "type": "Person"}],
        "relationships": [],
        "confidence": 0.9,
        "importance": 0.6,
        "stability": "stable",
        "reusability": "high",
    })


def _decision():
    return DeduplicationDecision(
        decision_id="decision-1",
        user_id="transaction-test-user",
        operation=Operation.CREATE.value,
        source_memory_ids=(),
        target_memory_id=None,
        explanation="No existing candidate.",
        evidence=(),
        confidence=1.0,
        jev_escalated=False,
        reversible=True,
        mutation_plan=MutationPlan(Operation.CREATE.value, (), None),
    )


def _commit(engine, session):
    result = engine._apply(
        _incoming(),
        _decision(),
        "operation-1",
        session=session,
    )
    engine.operations.update_one(
        {"_id": "operation-1"},
        {"$set": {"result": result}},
        **({"session": session} if session is not None else {}),
    )
    engine._set_operation_state(
        "operation-1",
        OperationState.SYNC_PENDING,
        **({"session": session} if session is not None else {}),
    )
    engine._complete_if_synchronized(
        "operation-1",
        **({"session": session} if session is not None else {}),
    )


def test_mutation_journal_memory_outbox_and_operation_commit_in_one_session():
    engine = _engine()

    engine._run_transaction(lambda session: _commit(engine, session))

    assert len(engine.memories.rows) == 1
    assert len(engine.journals.rows) == 1
    assert len(engine.outbox.rows) == 1
    assert engine.operations.rows[0]["state"] == OperationState.COMPLETED.value
    assert all(
        session is not None
        for collection in (
            engine.memories,
            engine.journals,
            engine.outbox,
            engine.operations,
        )
        for session in collection.write_sessions
    )


def test_failed_transaction_rolls_back_memory_journal_operation_and_outbox():
    engine = _engine(fail_outbox=True)
    before_operation = deepcopy(engine.operations.rows[0])

    with pytest.raises(RuntimeError, match="injected Mongo write failure"):
        engine._run_transaction(lambda session: _commit(engine, session))

    assert engine.memories.rows == []
    assert engine.journals.rows == []
    assert engine.outbox.rows == []
    assert engine.operations.rows == [before_operation]


def test_recovery_replay_and_outbox_are_committed_in_one_transaction():
    original = _incoming().model_dump(mode="python")
    original.update({
        "memory_id": "memory-old",
        "content": "The user likes swimming.",
        "summary": "The user likes swimming.",
        "revision": 1,
        "status": "active",
    })
    desired = {
        **original,
        "content": "The user likes hiking.",
        "summary": "The user likes hiking.",
        "revision": 2,
        "metadata": {
            "last_deduplication": {"operation_id": "operation-1"},
        },
    }
    engine = _engine()
    engine.memories.rows.append(deepcopy(original))
    engine.operations.rows[0]["state"] = OperationState.RECOVERY_REQUIRED.value
    engine.journals.rows.append({
        "operation_id": "operation-1",
        "user_id": original["user_id"],
        "changed_memory_ids": ["memory-old"],
        "created_memory_ids": [],
        "originals": [original],
        "desired_documents": [desired],
    })

    outcome = engine.recover("operation-1", action="resume")

    assert outcome.recovered is True
    assert engine.memories.find_one({
        "user_id": original["user_id"],
        "memory_id": "memory-old",
    })["content"] == desired["content"]
    assert engine.operations.rows[0]["state"] == OperationState.COMPLETED.value
    assert len(engine.outbox.rows) == 1
    assert all(
        session is not None
        for collection in (
            engine.memories,
            engine.journals,
            engine.outbox,
            engine.operations,
        )
        for session in collection.write_sessions
    )


def test_review_resolution_commits_memory_journal_outbox_and_review_together():
    engine = _engine()
    old_memory = _incoming().model_dump(mode="python")
    old_memory.update({
        "memory_id": "memory-old",
        "content": "The user worked at OldCo.",
        "summary": "The user worked at OldCo.",
        "revision": 1,
        "status": "active",
        "validity": {
            "valid_from": utc_now(),
            "valid_until": None,
            "is_current": True,
        },
    })
    engine.memories.rows.append(old_memory)
    engine.reviews.rows.append({
        "review_id": "review-1",
        "user_id": "transaction-test-user",
        "memory_id": "memory-1",
        "existing_memory_id": "memory-old",
        "status": "pending",
    })

    outcome = engine._commit_review_decision(
        "transaction-test-user",
        "review-1",
        _incoming(),
        Operation.SUPERSEDE.value,
        "memory-old",
        review_resolution={
            "resolved_by": "human",
            "action": "accept_newer",
            "target_memory_id": "memory-old",
        },
    )

    assert outcome["status"] == "processed"
    assert engine.reviews.rows[0]["status"] == "resolved"
    assert all(
        session is not None
        for collection in (
            engine.memories,
            engine.journals,
            engine.outbox,
            engine.operations,
            engine.reviews,
        )
        for session in collection.write_sessions
    )
    assert engine.memories.find_one({
        "user_id": "transaction-test-user",
        "memory_id": "memory-old",
    })["validity"]["is_current"] is False
    assert engine.memories.find_one({
        "user_id": "transaction-test-user",
        "memory_id": "memory-1",
    }) is not None
    assert len(engine.journals.rows) == 1
    assert len(engine.outbox.rows) == 2


def test_standalone_fallback_uses_journaled_mutation_without_sessions():
    engine = _engine()
    engine.use_transactions = False

    engine._run_transaction(lambda session: _commit(engine, session))

    assert engine.memories.rows[0]["memory_id"] == "memory-1"
    assert engine.journals.rows[0]["desired_documents"][0]["memory_id"] == "memory-1"
    assert engine.operations.rows[0]["state"] == OperationState.COMPLETED.value
    assert all(
        session is None
        for collection in (
            engine.memories,
            engine.journals,
            engine.outbox,
            engine.operations,
        )
        for session in collection.sessions
    )


def test_transaction_not_supported_falls_back_to_journal_mode(caplog):
    engine = _engine()

    class _UnsupportedSession(_Session):
        def with_transaction(self, _callback):
            raise OperationFailure(
                "Transaction numbers are only allowed on a replica set member or mongos",
                code=20,
            )

    class _UnsupportedClient:
        def start_session(self):
            return _UnsupportedSession([])

    engine.database = SimpleNamespace(client=_UnsupportedClient())
    called = []

    result = engine._run_transaction(
        lambda session: called.append(session) or "journal-fallback"
    )

    assert result == "journal-fallback"
    assert called == [None]
    assert engine.use_transactions is False
    assert "journal-based recovery" in caplog.text


@pytest.mark.parametrize(
    ("hello", "expected"),
    [
        ({"setName": "replica"}, True),
        ({"msg": "isdbgrid"}, True),
        ({"serviceId": "load-balanced"}, True),
        ({"logicalSessionTimeoutMinutes": 30}, False),
    ],
)
def test_transaction_detection_requires_transaction_capable_topology(
    hello,
    expected,
):
    class _Admin:
        def command(self, name):
            assert name == "hello"
            return hello

    client = SimpleNamespace(
        admin=_Admin(),
        start_session=lambda: None,
    )

    assert DeduplicationEngine._detect_transaction_support(
        SimpleNamespace(client=client)
    ) is expected
