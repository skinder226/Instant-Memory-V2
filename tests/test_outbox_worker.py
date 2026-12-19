import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from instant_memory.deduplication_engine import DeduplicationEngine
from instant_memory.outbox_worker import OutboxWorker


def _set_path(document, path, value):
    parts = path.split(".")
    target = document
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value


class _Outbox:
    def __init__(self, row):
        self.row = deepcopy(row)
        self.last_query = None

    def find_one_and_update(self, query, update, **_kwargs):
        self.last_query = query
        for path, value in update["$set"].items():
            _set_path(self.row, path, value)
        for path, value in update.get("$inc", {}).items():
            _set_path(
                self.row,
                path,
                self.row.get(path.split(".")[0], {}).get(
                    path.split(".")[-1],
                    0,
                ) + value,
            )
        return deepcopy(self.row)

    def update_one(self, query, update):
        self.last_update_query = query
        if (
            query["_id"] != self.row["_id"]
            or query["version"] != self.row["version"]
            or query.get("pinecone.claim_token")
            != self.row["pinecone"].get("claim_token")
        ):
            return SimpleNamespace(matched_count=0)
        for path, value in update["$set"].items():
            _set_path(self.row, path, value)
        return SimpleNamespace(matched_count=1)


class _AtomicClaimOutbox(_Outbox):
    def find_one_and_update(self, query, update, **_kwargs):
        branches = query["$or"]
        eligible = False
        now = datetime.now(timezone.utc)
        for branch in branches:
            status_path, expected_status = next(
                (key, value)
                for key, value in branch.items()
                if key.endswith(".status")
            )
            target = status_path.split(".")[0]
            row_target = self.row.get(target, {})
            if row_target.get("status") != expected_status:
                continue
            if expected_status == "pending":
                eligible = row_target.get("next_attempt_at") is None or (
                    row_target["next_attempt_at"] <= now
                )
            else:
                eligible = row_target.get("locked_until") < now
            if eligible:
                break
        if not eligible:
            return None
        for path, value in update["$set"].items():
            _set_path(self.row, path, value)
        for path, value in update.get("$inc", {}).items():
            target, field = path.split(".")
            self.row.setdefault(target, {})[field] = (
                self.row[target].get(field, 0) + value
            )
        return deepcopy(self.row)


class _MemoryStore:
    def __init__(self):
        self.updates = []

    def update_one(self, query, update):
        self.updates.append((query, update))
        return SimpleNamespace(matched_count=0)


def test_claim_assigns_a_fresh_fencing_token():
    outbox = _Outbox({
        "_id": "outbox-1",
        "version": 3,
        "memory_id": "memory-1",
        "user_id": "user-1",
        "updated_at": 1,
        "pinecone": {"status": "pending", "attempts": 0},
    })
    worker = OutboxWorker(SimpleNamespace(outbox=outbox))

    first = worker._claim("pinecone")
    second = worker._claim("pinecone")

    assert first["pinecone"]["claim_token"]
    assert second["pinecone"]["claim_token"]
    assert (
        first["pinecone"]["claim_token"]
        != second["pinecone"]["claim_token"]
    )


def test_workers_cannot_claim_the_same_live_lease_and_expired_lease_is_reclaimed():
    outbox = _AtomicClaimOutbox({
        "_id": "outbox-1",
        "version": 3,
        "memory_id": "memory-1",
        "user_id": "user-1",
        "updated_at": 1,
        "pinecone": {
            "status": "pending",
            "attempts": 0,
            "next_attempt_at": None,
        },
    })
    first_worker = OutboxWorker(
        SimpleNamespace(outbox=outbox),
        lease_seconds=60,
    )
    second_worker = OutboxWorker(
        SimpleNamespace(outbox=outbox),
        lease_seconds=60,
    )

    first = first_worker._claim("pinecone")
    assert second_worker._claim("pinecone") is None

    outbox.row["pinecone"]["locked_until"] = datetime.now(timezone.utc) - timedelta(seconds=1)
    reclaimed = second_worker._claim("pinecone")

    assert reclaimed is not None
    assert reclaimed["pinecone"]["claim_token"] != first["pinecone"]["claim_token"]
    assert outbox.row["pinecone"]["attempts"] == 2


def test_stale_worker_cannot_complete_or_mirror_sync_status():
    outbox = _Outbox({
        "_id": "outbox-1",
        "version": 3,
        "memory_id": "memory-1",
        "user_id": "user-1",
        "pinecone": {
            "status": "processing",
            "claim_token": "new-claim",
            "attempts": 2,
        },
    })
    memories = _MemoryStore()
    completion_calls = []
    engine = SimpleNamespace(
        outbox=outbox,
        memories=memories,
        _complete_if_synchronized=lambda operation_id: (
            completion_calls.append(operation_id)
        ),
    )
    worker = OutboxWorker(engine)
    stale_row = {
        "_id": "outbox-1",
        "version": 3,
        "memory_id": "memory-1",
        "user_id": "user-1",
        "operation_id": "operation-1",
        "pinecone": {
            "status": "processing",
            "claim_token": "expired-claim",
            "attempts": 1,
        },
    }

    worker._complete("pinecone", stale_row)

    assert (
        outbox.last_update_query["pinecone.claim_token"]
        == "expired-claim"
    )
    assert memories.updates == []
    assert completion_calls == []


def test_failure_from_stale_claim_does_not_change_memory_status():
    outbox = _Outbox({
        "_id": "outbox-1",
        "version": 3,
        "memory_id": "memory-1",
        "user_id": "user-1",
        "pinecone": {
            "status": "processing",
            "claim_token": "new-claim",
            "attempts": 2,
        },
    })
    memories = _MemoryStore()
    worker = OutboxWorker(SimpleNamespace(outbox=outbox, memories=memories))
    stale_row = {
        "_id": "outbox-1",
        "version": 3,
        "memory_id": "memory-1",
        "user_id": "user-1",
        "pinecone": {
            "status": "processing",
            "claim_token": "expired-claim",
            "attempts": 1,
        },
    }

    worker._fail("pinecone", stale_row, RuntimeError("stale worker"))

    assert memories.updates == []


def test_memory_sync_status_is_guarded_by_memory_revision():
    memories = _MemoryStore()
    worker = OutboxWorker(SimpleNamespace(memories=memories, outbox=None))

    worker._set_memory_sync_status(
        "pinecone",
        {
            "user_id": "user-1",
            "memory_id": "memory-1",
            "memory_revision": 5,
        },
        "completed",
        None,
    )

    assert memories.updates[0][0] == {
        "user_id": "user-1",
        "memory_id": "memory-1",
        "revision": 5,
    }


def test_retry_failure_updates_only_its_target_and_keeps_event_retryable():
    outbox = _Outbox({
        "_id": "outbox-1",
        "version": 3,
        "memory_id": "memory-1",
        "user_id": "user-1",
        "pinecone": {
            "status": "processing",
            "claim_token": "active-claim",
            "attempts": 1,
        },
        "neo4j": {"status": "completed", "attempts": 1},
    })
    memories = _MemoryStore()
    worker = OutboxWorker(
        SimpleNamespace(outbox=outbox, memories=memories),
        backoff_base=0,
    )
    row = deepcopy(outbox.row)

    worker._fail("pinecone", row, RuntimeError("temporary outage"))

    assert outbox.row["pinecone"]["status"] == "pending"
    assert outbox.row["pinecone"]["error"] == "RuntimeError: temporary outage"
    assert outbox.row["pinecone"]["next_attempt_at"] is not None
    assert outbox.row["pinecone"]["claim_token"] is None
    assert outbox.row["neo4j"]["status"] == "completed"
    assert memories.updates


def test_retry_limit_moves_only_failed_target_to_dead_letter():
    outbox = _Outbox({
        "_id": "outbox-1",
        "version": 3,
        "memory_id": "memory-1",
        "user_id": "user-1",
        "pinecone": {
            "status": "processing",
            "claim_token": "active-claim",
            "attempts": 4,
        },
        "neo4j": {"status": "pending", "attempts": 0},
    })
    worker = OutboxWorker(
        SimpleNamespace(outbox=outbox, memories=_MemoryStore()),
        max_attempts=4,
    )

    worker._fail("pinecone", deepcopy(outbox.row), RuntimeError("permanent"))

    assert outbox.row["pinecone"]["status"] == "failed"
    assert outbox.row["pinecone"]["next_attempt_at"] is None
    assert outbox.row["neo4j"]["status"] == "pending"


def test_sync_rechecks_mongodb_after_a_concurrent_memory_update():
    class _ChangingMemories:
        def __init__(self):
            self.reads = iter([
                {"revision": 1, "status": "active", "content": "old"},
                {"revision": 2, "status": "active", "content": "new"},
                {"revision": 2, "status": "active", "content": "new"},
            ])

        def find_one(self, _query):
            return next(self.reads)

    synced_revisions = []
    worker = OutboxWorker(
        SimpleNamespace(memories=_ChangingMemories(), outbox=None),
    )
    worker._sync_pinecone = lambda _row, memory: synced_revisions.append(
        memory["revision"]
    )

    worker._sync_until_current("pinecone", {
        "user_id": "user-1",
        "memory_id": "memory-1",
        "operation": "upsert",
    })

    assert synced_revisions == [1, 2]


def test_stale_delete_event_uses_current_active_mongodb_memory():
    class _Pinecone(_MemoryStore):
        def __init__(self):
            super().__init__()
            self.upserts = []
            self.deletes = []

        def upsert(self, *, vectors, namespace):
            self.upserts.append((vectors, namespace))

        def delete(self, *, ids, namespace):
            self.deletes.append((ids, namespace))

        def fetch(self, *, ids, namespace):
            return {"vectors": {ids[0]: {}}}

    pinecone = _Pinecone()
    worker = OutboxWorker(
        SimpleNamespace(memories=None, outbox=None),
        pinecone_index=pinecone,
        embed=lambda _text: [0.1],
    )

    worker._sync_pinecone(
        {
            "memory_id": "memory-1",
            "user_id": "user-1",
            "operation": "delete",
        },
        {
            "memory_id": "memory-1",
            "user_id": "user-1",
            "status": "active",
            "content": "Current MongoDB fact",
            "summary": "Current MongoDB fact",
        },
    )

    assert len(pinecone.upserts) == 1
    assert pinecone.deletes == []


def test_superseded_memory_remains_indexed_as_history():
    class _Pinecone(_MemoryStore):
        def __init__(self):
            super().__init__()
            self.upserts = []
            self.deletes = []

        def upsert(self, *, vectors, namespace):
            self.upserts.append((vectors, namespace))

        def delete(self, *, ids, namespace):
            self.deletes.append((ids, namespace))

        def fetch(self, *, ids, namespace):
            return {"vectors": {ids[0]: {}}}

    pinecone = _Pinecone()
    worker = OutboxWorker(
        SimpleNamespace(memories=None, outbox=None),
        pinecone_index=pinecone,
        embed=lambda _text: [0.1],
    )
    worker._sync_pinecone(
        {
            "memory_id": "memory-old",
            "user_id": "user-1",
            "operation": "upsert",
        },
        {
            "memory_id": "memory-old",
            "user_id": "user-1",
            "status": "superseded",
            "content": "The user previously worked at Google.",
            "summary": "Former employment at Google.",
        },
    )

    assert len(pinecone.upserts) == 1
    assert pinecone.upserts[0][0][0]["metadata"]["status"] == "superseded"
    assert pinecone.deletes == []


def test_reindex_all_reconciles_active_and_archived_memories_by_user():
    class _MemoryInventory:
        def find(self, query):
            rows = [
                {"user_id": "user-1", "memory_id": "active-1", "status": "active"},
                {"user_id": "user-1", "memory_id": "superseded-1", "status": "superseded"},
                {"user_id": "user-1", "memory_id": "archived-1", "status": "archived"},
                {"user_id": "user-2", "memory_id": "other-user", "status": "active"},
            ]
            return [
                row for row in rows
                if all(row.get(key) == value for key, value in query.items())
            ]

    class _QueuedChanges:
        def __init__(self):
            self.updates = []

        def update_one(self, query, update, **kwargs):
            self.updates.append((query, update, kwargs))

    outbox = _QueuedChanges()
    engine = SimpleNamespace(memories=_MemoryInventory(), outbox=outbox)

    queued = DeduplicationEngine.reindex_all(engine, user_id="user-1")

    assert queued == 3
    assert [
        update[1]["$set"]["operation"]
        for update in outbox.updates
    ] == ["upsert", "upsert", "delete"]
    assert [update[0]["user_id"] for update in outbox.updates] == [
        "user-1",
        "user-1",
        "user-1",
    ]

def test_graph_params_materialize_relationships_and_dependency_metadata():
    memory = {
        "user_id": "user-1",
        "memory_id": "memory-1",
        "memory_type": "personal",
        "content": "The user uses C++ at Google; backend development depends on Python.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "C++", "type": "ProgrammingLanguage"},
            {"name": "Google", "type": "Organization"},
            {"name": "Backend Development", "type": "Concept"},
            {"name": "Python", "type": "ProgrammingLanguage"},
            {"name": "Dark Mode", "type": "Concept"},
            {"name": "Applications", "type": "Concept"},
        ],
        "relationships": [
            {"subject": "User", "predicate": "USES", "object": "C++"},
            {"subject": "User", "predicate": "USES_AT", "object": "Google"},
            {"subject": "Dark Mode", "predicate": "PREFERRED_WHEN_USING", "object": "Applications"},
        ],
        "metadata": {
            "depends_on": {"Backend Development": "Python"},
        },
    }

    params = OutboxWorker._graph_params(memory)
    edges = {
        (edge["subject_key"], edge["predicate"], edge["object_key"])
        for edge in params["relationships"]
    }

    assert ("user", "USES", "c++") in edges
    assert ("user", "USES_AT", "google") in edges
    assert ("backend development", "DEPENDS_ON", "python") in edges
    assert ("dark mode", "PREFERRED_WHEN_USING", "applications") in edges
    assert json.loads(params["metadata_json"])["depends_on"] == {
        "Backend Development": "Python"
    }
