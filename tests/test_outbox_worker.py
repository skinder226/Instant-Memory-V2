from copy import deepcopy
from types import SimpleNamespace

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
