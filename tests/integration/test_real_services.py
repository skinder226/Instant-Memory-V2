from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from uuid import uuid4

import pytest
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError

from instant_memory.config import (
    build_embedder,
    load_settings,
)
from instant_memory.deduplication_engine import (
    DeduplicationEngine,
    JevClient,
)
from instant_memory.outbox_worker import OutboxWorker
from instant_memory.schema import MemorySchema


class _BlockedIntegration(RuntimeError):
    pass


@dataclass
class _RealStack:
    run_id: str
    settings: object
    mongo_client: MongoClient
    database: object
    pinecone_index: object
    neo4j_driver: object
    embed: object
    engine: DeduplicationEngine
    worker: OutboxWorker
    user_ids: list[str] = field(default_factory=list)

    def new_user(self, label: str) -> str:
        user_id = f"im_it_{self.run_id}_{label}"
        if user_id not in self.user_ids:
            self.user_ids.append(user_id)
        return user_id


def _field(value, name: str, default=None):
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _memory(user_id: str, memory_id: str, company: str) -> MemorySchema:
    return MemorySchema.model_validate({
        "memory_id": memory_id,
        "user_id": user_id,
        "memory_type": "personal",
        "content": f"The user works at {company}.",
        "summary": f"User works at {company}.",
        "category": "Employment",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": company, "type": "Organization"},
        ],
        "relationships": [
            {
                "subject": "User",
                "predicate": "works_at",
                "object": company,
            },
        ],
        "confidence": 0.95,
        "importance": 0.75,
        "stability": "changing",
        "reusability": "high",
    })


def _cleanup_test_resources(
    *,
    mongo_client,
    database,
    database_name: str,
    owns_database: bool,
    pinecone_index,
    neo4j_driver,
    user_ids: list[str],
) -> None:
    errors: list[str] = []
    if neo4j_driver is not None:
        try:
            with neo4j_driver.session() as session:
                session.run(
                    "MATCH (n) WHERE n.user_id IN $user_ids "
                    "DETACH DELETE n",
                    user_ids=user_ids,
                ).consume()
                remaining = session.run(
                    "MATCH (n) WHERE n.user_id IN $user_ids "
                    "RETURN count(n) AS count",
                    user_ids=user_ids,
                ).single()
                if remaining and remaining["count"]:
                    raise RuntimeError("test-owned Neo4j nodes remain")
        except Exception as exc:
            errors.append(f"Neo4j:{type(exc).__name__}")

    if pinecone_index is not None:
        try:
            for user_id in user_ids:
                try:
                    pinecone_index.delete(
                        delete_all=True,
                        namespace=user_id,
                    )
                except Exception as exc:
                    if type(exc).__name__ != "NotFoundException":
                        raise
            for _ in range(10):
                stats = pinecone_index.describe_index_stats()
                namespaces = _field(stats, "namespaces", {}) or {}
                if all(
                    int(_field(namespaces.get(user_id, {}), "vector_count", 0) or 0)
                    == 0
                    for user_id in user_ids
                ):
                    break
                time.sleep(1)
            else:
                raise RuntimeError("test-owned Pinecone vectors remain")
        except Exception as exc:
            errors.append(f"Pinecone:{type(exc).__name__}")

    if mongo_client is not None and owns_database:
        try:
            mongo_client.drop_database(database_name)
            if database is not None and database.list_collection_names():
                raise RuntimeError("test MongoDB database remains")
        except Exception as exc:
            errors.append(f"MongoDB:{type(exc).__name__}")
        finally:
            mongo_client.close()

    if neo4j_driver is not None:
        try:
            neo4j_driver.close()
        except Exception as exc:
            errors.append(f"Neo4j close:{type(exc).__name__}")

    if errors:
        pytest.fail(
            "Integration cleanup failed for test-owned resources: "
            + ", ".join(errors)
        )


def _drain_target(stack: _RealStack, target: str, user_id: str, memory_id: str) -> None:
    for _ in range(100):
        row = stack.database.outbox.find_one({
            "user_id": user_id,
            "memory_id": memory_id,
        })
        if row and (row.get(target) or {}).get("status") == "completed":
            return
        if not stack.worker.process_one(target):
            raise AssertionError(
                f"Outbox target {target} had no eligible event for test memory"
            )
    raise AssertionError(f"Outbox target {target} did not complete in 100 claims")


def _drain_all_pending(stack: _RealStack, target: str) -> None:
    for _ in range(100):
        if stack.database.outbox.find_one({f"{target}.status": "pending"}) is None:
            return
        if not stack.worker.process_one(target):
            raise AssertionError(f"Outbox target {target} has pending work but no claim")
    raise AssertionError(f"Outbox target {target} did not drain in 100 claims")


@pytest.fixture(scope="module")
def real_stack():
    if os.getenv("INSTANT_MEMORY_REAL_INTEGRATION") != "1":
        pytest.skip(
            "BLOCKED: set INSTANT_MEMORY_REAL_INTEGRATION=1 to enable "
            "isolated real-service tests"
        )

    try:
        settings = load_settings()
    except Exception as exc:
        pytest.skip(
            "BLOCKED: database configuration is unavailable "
            f"({type(exc).__name__})"
        )
    if not settings.pinecone_enabled or not settings.neo4j_enabled:
        pytest.skip(
            "BLOCKED: both Pinecone and Neo4j must be configured for this "
            "real-service suite"
        )

    run_id = uuid4().hex
    base_user_id = f"im_it_{run_id}"
    test_database_name = f"im_it_{run_id}"
    if test_database_name == settings.mongodb_db:
        pytest.fail("Unsafe integration configuration: test database is not isolated.")

    mongo_client = None
    database = None
    owns_database = False
    neo4j_driver = None
    pinecone_index = None
    stack = None
    owned_user_ids: list[str] = []
    try:
        mongo_client = MongoClient(
            settings.mongodb_uri,
            tz_aware=True,
            serverSelectionTimeoutMS=settings.mongodb_timeout_ms,
            connectTimeoutMS=settings.mongodb_timeout_ms,
            maxPoolSize=settings.mongodb_max_pool,
        )
        try:
            hello = mongo_client.admin.command("hello")
        except Exception as exc:
            raise _BlockedIntegration(
                f"MongoDB connection failed ({type(exc).__name__})"
            ) from None
        if not (
            hello.get("setName")
            or hello.get("msg") == "isdbgrid"
            or hello.get("serviceId")
        ):
            pytest.skip(
                "BLOCKED: configured MongoDB topology does not support "
                "transactions"
            )
        database = mongo_client[test_database_name]

        from pinecone import Pinecone

        try:
            pinecone_client = Pinecone(api_key=settings.pinecone_api_key)
            if settings.pinecone_host:
                pinecone_index = pinecone_client.Index(
                    host=settings.pinecone_host
                )
            else:
                indexes = pinecone_client.list_indexes()
                names = (
                    indexes.names()
                    if hasattr(indexes, "names")
                    else [
                        index.name
                        for index in getattr(indexes, "indexes", [])
                    ]
                )
                if settings.pinecone_index not in names:
                    pytest.skip(
                        "BLOCKED: configured Pinecone index does not exist; "
                        "the test will not create or alter an index"
                    )
                pinecone_index = pinecone_client.Index(
                    settings.pinecone_index
                )
            stats = pinecone_index.describe_index_stats()
        except pytest.skip.Exception:
            raise
        except Exception as exc:
            raise _BlockedIntegration(
                f"Pinecone connection failed ({type(exc).__name__})"
            ) from None
        dimension = _field(stats, "dimension")
        if not isinstance(dimension, int) or dimension <= 0:
            pytest.skip(
                "BLOCKED: Pinecone did not report a valid vector dimension"
            )
        namespaces = _field(stats, "namespaces", {}) or {}
        if base_user_id in namespaces:
            pytest.skip(
                "BLOCKED: generated Pinecone test namespace already exists"
            )

        try:
            embed = build_embedder(settings)
            probe_vector = embed(f"synthetic integration probe {run_id}")
        except Exception as exc:
            raise _BlockedIntegration(
                f"Embedding service call failed ({type(exc).__name__})"
            ) from None
        if len(probe_vector) != dimension:
            pytest.fail(
                "Embedding dimension does not match the existing Pinecone "
                f"index ({len(probe_vector)} versus {dimension})"
            )

        from neo4j import GraphDatabase

        try:
            neo4j_driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password),
            )
            neo4j_driver.verify_connectivity()
            with neo4j_driver.session() as session:
                existing_user = session.run(
                    "MATCH (n {user_id: $user_id}) RETURN count(n) AS count",
                    user_id=base_user_id,
                ).single()
        except Exception as exc:
            raise _BlockedIntegration(
                f"Neo4j connection failed ({type(exc).__name__})"
            ) from None
        if existing_user and existing_user["count"]:
                pytest.skip(
                    "BLOCKED: generated Neo4j test identity already exists"
                )
        owned_user_ids.append(base_user_id)

        owns_database = True
        engine = DeduplicationEngine(
            database,
            pinecone_index=pinecone_index,
            neo4j_driver=neo4j_driver,
            embedding_function=embed,
            jev=JevClient(
                api_key=settings.jev_api_key,
                model=settings.jev_model,
                url=settings.jev_url,
            ),
            candidate_limit=settings.candidate_limit,
            min_confidence=settings.jev_min_confidence,
            strict_confidence=settings.jev_strict_confidence,
            vector_min_score=settings.vector_min_score,
        )
        worker = OutboxWorker(
            engine,
            pinecone_index=pinecone_index,
            neo4j_driver=neo4j_driver,
            embed=embed,
            embedding_dimensions=dimension,
            lease_seconds=settings.worker_lease_seconds,
            max_attempts=settings.worker_max_attempts,
            backoff_base=0,
            backoff_cap=settings.worker_backoff_cap,
        )
        try:
            worker.ensure_graph_schema()
        except Exception as exc:
            raise _BlockedIntegration(
                f"Neo4j test schema is unavailable ({type(exc).__name__})"
            ) from None
        stack = _RealStack(
            run_id=run_id,
            settings=settings,
            mongo_client=mongo_client,
            database=database,
            pinecone_index=pinecone_index,
            neo4j_driver=neo4j_driver,
            embed=embed,
            engine=engine,
            worker=worker,
            user_ids=owned_user_ids,
        )
    except BaseException as exc:
        _cleanup_test_resources(
            mongo_client=mongo_client,
            database=database,
            database_name=test_database_name,
            owns_database=owns_database,
            pinecone_index=pinecone_index,
            neo4j_driver=neo4j_driver,
            user_ids=stack.user_ids if stack else owned_user_ids,
        )
        if isinstance(exc, pytest.skip.Exception):
            raise
        if isinstance(exc, _BlockedIntegration):
            pytest.skip(f"BLOCKED: {exc}")
        raise
    try:
        yield stack
    finally:
        _cleanup_test_resources(
            mongo_client=mongo_client,
            database=database,
            database_name=test_database_name,
            owns_database=owns_database,
            pinecone_index=pinecone_index,
            neo4j_driver=neo4j_driver,
            user_ids=stack.user_ids if stack else owned_user_ids,
        )


def test_real_mongodb_crud_unique_indexes_and_transaction_rollback(real_stack):
    database = real_stack.database
    user_id = real_stack.new_user("mongo")
    memory_id = f"{real_stack.run_id}_crud"
    memory = _memory(user_id, memory_id, f"CRUDCo{real_stack.run_id[:6]}")
    document = memory.model_dump(mode="python")

    memory_indexes = database.memories.index_information()
    assert any(
        list(details["key"]) == [("user_id", 1), ("memory_id", 1)]
        and details.get("unique") is True
        for details in memory_indexes.values()
    )
    operation_indexes = database.operations.index_information()
    assert any(
        list(details["key"]) == [("user_id", 1), ("idempotency_key", 1)]
        and details.get("unique") is True
        for details in operation_indexes.values()
    )

    database.memories.insert_one(document)
    assert database.memories.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })["content"] == memory.content
    database.memories.update_one(
        {"user_id": user_id, "memory_id": memory_id},
        {"$set": {"content": "Updated CRUD fact", "revision": 2}},
    )
    updated = database.memories.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })
    assert updated["revision"] == 2
    updated["summary"] = "Replacement CRUD fact"
    database.memories.replace_one(
        {"user_id": user_id, "memory_id": memory_id},
        updated,
    )
    database.memories.update_one(
        {"user_id": user_id, "memory_id": memory_id},
        {"$set": {"status": "archived"}},
    )
    assert database.memories.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })["status"] == "archived"

    idempotency_key = f"{real_stack.run_id}_unique_operation"
    database.operations.insert_one({
        "_id": f"{real_stack.run_id}_op_a",
        "user_id": user_id,
        "idempotency_key": idempotency_key,
    })
    with pytest.raises(DuplicateKeyError):
        database.operations.insert_one({
            "_id": f"{real_stack.run_id}_op_b",
            "user_id": user_id,
            "idempotency_key": idempotency_key,
        })

    committed_id = f"{real_stack.run_id}_committed"
    with real_stack.mongo_client.start_session() as session:
        with session.start_transaction():
            database.memories.insert_one(
                {
                    **_memory(user_id, committed_id, "TxnCo").model_dump(
                        mode="python"
                    ),
                    "revision": 1,
                    "status": "active",
                },
                session=session,
            )
            database.mutation_journals.insert_one(
                {
                    "operation_id": committed_id,
                    "user_id": user_id,
                    "originals": [],
                    "desired_documents": [],
                },
                session=session,
            )
            database.operations.insert_one(
                {
                    "_id": committed_id,
                    "user_id": user_id,
                    "idempotency_key": committed_id,
                    "state": "COMPLETED",
                },
                session=session,
            )
            database.outbox.insert_one(
                {
                    "user_id": user_id,
                    "memory_id": committed_id,
                    "operation_id": committed_id,
                },
                session=session,
            )
    assert database.memories.find_one({"memory_id": committed_id})
    assert database.mutation_journals.find_one({"operation_id": committed_id})
    assert database.operations.find_one({"_id": committed_id})
    assert database.outbox.find_one({"memory_id": committed_id})

    aborted_id = f"{real_stack.run_id}_aborted"

    class _IntentionalAbort(Exception):
        pass

    with pytest.raises(_IntentionalAbort):
        with real_stack.mongo_client.start_session() as session:
            with session.start_transaction():
                database.memories.insert_one(
                    _memory(user_id, aborted_id, "AbortCo").model_dump(
                        mode="python"
                    ),
                    session=session,
                )
                database.mutation_journals.insert_one(
                    {
                        "operation_id": aborted_id,
                        "user_id": user_id,
                    },
                    session=session,
                )
                database.operations.insert_one(
                    {
                        "_id": aborted_id,
                        "user_id": user_id,
                        "idempotency_key": aborted_id,
                    },
                    session=session,
                )
                database.outbox.insert_one(
                    {
                        "user_id": user_id,
                        "memory_id": aborted_id,
                        "operation_id": aborted_id,
                    },
                    session=session,
                )
                raise _IntentionalAbort
    assert database.memories.find_one({"memory_id": aborted_id}) is None
    assert database.mutation_journals.find_one({"operation_id": aborted_id}) is None
    assert database.operations.find_one({"_id": aborted_id}) is None
    assert database.outbox.find_one({"memory_id": aborted_id}) is None

    assert database.memories.delete_one({
        "user_id": user_id,
        "memory_id": memory_id,
    }).deleted_count == 1


def test_real_save_duplicate_and_mongodb_pinecone_neo4j_round_trip(real_stack):
    user_id = real_stack.new_user("roundtrip")
    memory_id = f"{real_stack.run_id}_fact"
    company = f"RoundTripCo{real_stack.run_id[:6]}"
    memory = _memory(user_id, memory_id, company)

    first = real_stack.engine.process(memory)
    repeated = real_stack.engine.process(memory)
    duplicate = real_stack.engine.process(
        memory.model_copy(update={"memory_id": f"{memory_id}_duplicate"})
    )
    assert first["status"] == "processed"
    assert repeated["status"] in {"already_processing", "already_processed"}
    assert duplicate["result"]["action"] == "duplicate"
    assert real_stack.database.memories.count_documents({
        "user_id": user_id,
        "fingerprint": real_stack.database.memories.find_one({
            "user_id": user_id,
            "memory_id": memory_id,
        })["fingerprint"],
    }) == 1
    assert real_stack.database.operations.count_documents({
        "user_id": user_id,
        "idempotency_key": memory_id,
    }) == 1
    assert real_stack.database.mutation_journals.find_one({
        "operation_id": first["operation_id"],
    })
    assert real_stack.database.outbox.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })["pinecone"]["status"] == "pending"

    _drain_target(real_stack, "pinecone", user_id, memory_id)
    outbox = real_stack.database.outbox.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })
    assert outbox["pinecone"]["status"] == "completed"
    assert outbox["neo4j"]["status"] == "pending"
    _drain_target(real_stack, "neo4j", user_id, memory_id)
    assert real_stack.engine.process(memory)["status"] == "already_processed"
    outbox = real_stack.database.outbox.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })
    assert outbox["neo4j"]["status"] == "completed"

    fetched = real_stack.pinecone_index.fetch(
        ids=[memory_id],
        namespace=user_id,
    )
    vectors = _field(fetched, "vectors", {}) or {}
    vector = vectors.get(memory_id)
    assert vector is not None
    metadata = _field(vector, "metadata", {}) or {}
    assert metadata.get("memory_id") == memory_id
    assert metadata.get("user_id") == user_id

    vector_query = real_stack.pinecone_index.query(
        vector=real_stack.embed(memory.content),
        top_k=5,
        namespace=user_id,
        include_metadata=True,
        filter={"user_id": {"$eq": user_id}},
    )
    matches = _field(vector_query, "matches", []) or []
    assert any(_field(match, "id") == memory_id for match in matches)

    with real_stack.neo4j_driver.session() as session:
        graph_memory = session.run(
            "MATCH (m:Memory {user_id: $user_id, memory_id: $memory_id}) "
            "RETURN count(m) AS count, min(m.revision) AS revision",
            user_id=user_id,
            memory_id=memory_id,
        ).single()
        relation = session.run(
            "MATCH (s:Entity {user_id: $user_id})"
            "-[r:WORKS_AT {user_id: $user_id, memory_id: $memory_id}]->"
            "(o:Entity {user_id: $user_id}) "
            "RETURN count(r) AS count",
            user_id=user_id,
            memory_id=memory_id,
        ).single()
        assert graph_memory is not None
        assert graph_memory["count"] == 1
        assert graph_memory["revision"] == 1
        assert relation["count"] == 1

    isolated_user = real_stack.new_user("isolated")
    isolated_memory = _memory(
        isolated_user,
        memory_id,
        f"IsolatedCo{real_stack.run_id[:6]}",
    )
    real_stack.engine.process(isolated_memory)
    assert real_stack.database.memories.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })["content"] != real_stack.database.memories.find_one({
        "user_id": isolated_user,
        "memory_id": memory_id,
    })["content"]
    isolated_query = real_stack.pinecone_index.query(
        vector=real_stack.embed(memory.content),
        top_k=5,
        namespace=isolated_user,
        include_metadata=True,
        filter={"user_id": {"$eq": user_id}},
    )
    assert not (_field(isolated_query, "matches", []) or [])
    with real_stack.neo4j_driver.session() as session:
        assert session.run(
            "MATCH (m:Memory {user_id: $user_id, memory_id: $memory_id}) "
            "RETURN count(m) AS count",
            user_id=isolated_user,
            memory_id=f"{memory_id}_not_present",
        ).single()["count"] == 0

    real_stack.engine._queue_sync(
        user_id,
        memory_id,
        f"{real_stack.run_id}_stale_delete",
        operation="delete",
    )
    _drain_target(real_stack, "pinecone", user_id, memory_id)
    _drain_target(real_stack, "neo4j", user_id, memory_id)
    assert real_stack.pinecone_index.fetch(
        ids=[memory_id],
        namespace=user_id,
    ).vectors.get(memory_id) is not None
    with real_stack.neo4j_driver.session() as session:
        assert session.run(
            "MATCH (m:Memory {user_id: $user_id, memory_id: $memory_id}) "
            "RETURN count(m) AS count",
            user_id=user_id,
            memory_id=memory_id,
        ).single()["count"] == 1


def test_real_recovery_resume_rollback_and_newer_revision_guard(real_stack):
    user_id = real_stack.new_user("recovery")
    memory_id = f"{real_stack.run_id}_recover"
    original_schema = _memory(user_id, memory_id, "OriginalCo")
    original = {
        **original_schema.model_dump(mode="python"),
        "revision": 5,
        "status": "active",
    }
    real_stack.database.memories.insert_one(deepcopy(original))

    operation_id = f"{real_stack.run_id}_recovery_op"
    desired_schema = _memory(user_id, memory_id, "UpdatedCo")
    from instant_memory.deduplication_engine import _fingerprint

    desired = {
        **desired_schema.model_dump(mode="python"),
        "revision": 6,
        "status": "active",
        "metadata": {
            "last_deduplication": {"operation_id": operation_id},
        },
        "fingerprint": _fingerprint(desired_schema).value,
    }
    real_stack.database.operations.insert_one({
        "_id": operation_id,
        "user_id": user_id,
        "state": "RECOVERY_REQUIRED",
    })
    real_stack.database.mutation_journals.insert_one({
        "operation_id": operation_id,
        "user_id": user_id,
        "changed_memory_ids": [memory_id],
        "created_memory_ids": [],
        "originals": [original],
        "desired_documents": [desired],
    })

    resumed = real_stack.engine.recover(operation_id, action="resume")
    assert resumed.recovered is True
    current = real_stack.database.memories.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })
    assert current["content"] == desired["content"]
    assert current["revision"] == 6
    assert real_stack.database.outbox.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })

    rolled_back = real_stack.engine.recover(operation_id, action="rollback")
    assert rolled_back.recovered is True
    restored = real_stack.database.memories.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })
    assert restored["content"] == original["content"]
    assert restored["revision"] == 7
    assert restored["metadata"]["recovery_rollback"]["operation_id"] == operation_id
    repeated_rollback = real_stack.engine.recover(
        operation_id,
        action="rollback",
    )
    assert repeated_rollback.recovered is True
    assert real_stack.database.memories.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })["revision"] == 7

    conflict_id = f"{real_stack.run_id}_conflict_op"
    newer = {
        **restored,
        "content": "The user works at LaterCo.",
        "revision": 9,
        "metadata": {
            "last_deduplication": {"operation_id": "later-operation"},
        },
    }
    real_stack.database.memories.replace_one(
        {"user_id": user_id, "memory_id": memory_id},
        newer,
    )
    real_stack.database.operations.insert_one({
        "_id": conflict_id,
        "user_id": user_id,
        "state": "RECOVERY_REQUIRED",
    })
    real_stack.database.mutation_journals.insert_one({
        "operation_id": conflict_id,
        "user_id": user_id,
        "changed_memory_ids": [memory_id],
        "created_memory_ids": [],
        "originals": [original],
        "desired_documents": [desired],
    })

    conflict = real_stack.engine.recover(conflict_id, action="resume")
    assert conflict.recovered is False
    assert real_stack.database.memories.find_one({
        "user_id": user_id,
        "memory_id": memory_id,
    })["content"] == newer["content"]
    assert real_stack.database.mutation_journals.find_one({
        "operation_id": conflict_id,
    })["recovery_conflict"]["memory_id"] == memory_id


def test_real_review_resolution_commits_memory_journal_and_outbox(real_stack):
    user_id = real_stack.new_user("review")
    target_id = f"{real_stack.run_id}_review_old"
    incoming_id = f"{real_stack.run_id}_review_new"
    target = {
        **_memory(user_id, target_id, "ReviewOldCo").model_dump(mode="python"),
        "revision": 1,
        "status": "active",
    }
    incoming = {
        **_memory(user_id, incoming_id, "ReviewNewCo").model_dump(mode="python"),
        "revision": 1,
        "status": "active",
    }
    real_stack.database.memories.insert_many([target, incoming])
    review_id = f"{real_stack.run_id}_review"
    real_stack.database.deduplication_reviews.insert_one({
        "review_id": review_id,
        "user_id": user_id,
        "memory_id": incoming_id,
        "existing_memory_id": target_id,
        "target_memory_id": target_id,
        "status": "pending",
        "decision": "needs_review",
    })

    outcome = real_stack.engine.resolve_review(
        user_id,
        review_id,
        action="supersede",
        target_memory_id=target_id,
    )

    assert outcome["status"] == "resolved"
    review = real_stack.database.deduplication_reviews.find_one({
        "review_id": review_id,
        "user_id": user_id,
    })
    assert review["status"] == "resolved"
    superseded = real_stack.database.memories.find_one({
        "user_id": user_id,
        "memory_id": target_id,
    })
    accepted = real_stack.database.memories.find_one({
        "user_id": user_id,
        "memory_id": incoming_id,
    })
    assert superseded["validity"]["is_current"] is False
    assert superseded["superseded_by"] == incoming_id
    assert accepted["validity"]["is_current"] is True
    operation_id = outcome["result"]["operation_id"]
    assert real_stack.database.mutation_journals.find_one({
        "operation_id": operation_id,
    })
    assert real_stack.database.outbox.count_documents({
        "user_id": user_id,
        "operation_id": operation_id,
    }) == 2


def test_real_outbox_stale_fencing_and_independent_retry(real_stack, monkeypatch):
    _drain_all_pending(real_stack, "pinecone")
    _drain_all_pending(real_stack, "neo4j")
    user_id = real_stack.new_user("outbox")
    memory = _memory(
        user_id,
        f"{real_stack.run_id}_outbox_memory",
        f"OutboxCo{real_stack.run_id[:6]}",
    )
    saved = real_stack.engine.process(memory)
    assert saved["status"] == "processed"

    stale_claim = real_stack.worker._claim("pinecone")
    assert stale_claim is not None
    real_stack.engine._queue_sync(
        user_id,
        memory.memory_id,
        f"{real_stack.run_id}_newer_outbox_event",
    )
    assert real_stack.worker._complete("pinecone", stale_claim) is False
    assert real_stack.database.memories.find_one({
        "user_id": user_id,
        "memory_id": memory.memory_id,
    })["sync_status"]["pinecone"]["status"] == "pending"

    original_sync = real_stack.worker._sync_pinecone
    fail_once = {"enabled": True}

    def fail_one_pinecone_event(row, document):
        if row["memory_id"] == memory.memory_id and fail_once["enabled"]:
            fail_once["enabled"] = False
            raise RuntimeError("controlled integration fault")
        return original_sync(row, document)

    monkeypatch.setattr(
        real_stack.worker,
        "_sync_pinecone",
        fail_one_pinecone_event,
    )
    assert real_stack.worker.process_one("pinecone") is True
    outbox = real_stack.database.outbox.find_one({
        "user_id": user_id,
        "memory_id": memory.memory_id,
    })
    assert outbox["pinecone"]["status"] == "pending"
    assert outbox["neo4j"]["status"] == "pending"

    _drain_target(real_stack, "neo4j", user_id, memory.memory_id)
    outbox = real_stack.database.outbox.find_one({
        "user_id": user_id,
        "memory_id": memory.memory_id,
    })
    assert outbox["neo4j"]["status"] == "completed"
    assert outbox["pinecone"]["status"] == "pending"

    _drain_target(real_stack, "pinecone", user_id, memory.memory_id)
    outbox = real_stack.database.outbox.find_one({
        "user_id": user_id,
        "memory_id": memory.memory_id,
    })
    assert outbox["pinecone"]["status"] == "completed"


def test_real_concurrent_duplicate_requests_create_one_memory(real_stack):
    user_id = real_stack.new_user("concurrent")
    memory = _memory(
        user_id,
        f"{real_stack.run_id}_concurrent_memory",
        f"ConcurrentCo{real_stack.run_id[:6]}",
    )

    with ThreadPoolExecutor(max_workers=5) as pool:
        outcomes = list(pool.map(real_stack.engine.process, [memory] * 5))

    assert all(outcome["status"] in {
        "processed",
        "already_processed",
        "already_processing",
    } for outcome in outcomes)
    assert real_stack.database.memories.count_documents({
        "user_id": user_id,
        "memory_id": memory.memory_id,
    }) == 1
    assert real_stack.database.operations.count_documents({
        "user_id": user_id,
        "idempotency_key": memory.memory_id,
    }) == 1


def test_real_extraction_save_pipeline_and_outbox_sync(real_stack, monkeypatch):
    if not (os.getenv("Mem_llm_Api") or os.getenv("NVIDIA_API_KEY")):
        pytest.skip("BLOCKED: Mem_llm_Api / NVIDIA_API_KEY is unavailable for real extraction")

    import instant_memory.config as config
    from instant_memory import save_mem

    user_id = real_stack.new_user("extraction")
    previous_engine = config._cache.get("engine")
    had_engine = "engine" in config._cache
    config._cache["engine"] = real_stack.engine
    monkeypatch.setattr(save_mem, "_start_background_sync", lambda: None)
    try:
        outcomes = save_mem.save_memory(
            user_id,
            (
                f"My favorite programming language is Python. "
                f"Integration reference {real_stack.run_id[:8]}."
            ),
            source_reliability=0.95,
        )
    finally:
        if had_engine:
            config._cache["engine"] = previous_engine
        else:
            config._cache.pop("engine", None)

    assert outcomes
    assert all(outcome["status"] != "failed" for outcome in outcomes)
    documents = list(real_stack.database.memories.find({"user_id": user_id}))
    assert documents
    for document in documents:
        assert real_stack.database.operations.find_one({
            "user_id": user_id,
            "idempotency_key": document["memory_id"],
        })
        assert real_stack.database.mutation_journals.find_one({
            "operation_id": real_stack.database.operations.find_one({
                "user_id": user_id,
                "idempotency_key": document["memory_id"],
            })["_id"],
        })
        _drain_target(
            real_stack,
            "pinecone",
            user_id,
            document["memory_id"],
        )
        _drain_target(
            real_stack,
            "neo4j",
            user_id,
            document["memory_id"],
        )


def test_real_typed_event_and_procedure_reach_mongodb_and_neo4j(real_stack):
    user_id = real_stack.new_user("typed-graph")
    event_id = f"evt_{real_stack.run_id}"
    event_memory_id = f"{real_stack.run_id}_event"
    procedure_id = f"proc_{real_stack.run_id}"
    procedure_memory_id = f"{real_stack.run_id}_procedure"

    event = MemorySchema.model_validate({
        "memory_id": event_memory_id,
        "user_id": user_id,
        "memory_type": "episodic",
        "content": "The user attended a project review in Seattle.",
        "summary": "The user attended a project review.",
        "category": "Event",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Seattle", "type": "Location"},
        ],
        "relationships": [
            {"subject": "User", "predicate": "ATTENDED", "object": "Project Review"},
            {"subject": "Project Review", "predicate": "LOCATED_IN", "object": "Seattle"},
        ],
        "timespan": {"start": "2025-03-14", "end": "2025-03-14"},
        "episodic_details": {
            "event_id": event_id,
            "participants": ["User"],
            "location": "Seattle",
            "actions": [
                {"order": 1, "action": "Presented the dashboard", "actor": "User"},
                {"order": 2, "action": "Agreed to revise the budget", "actor": "User"},
            ],
        },
        "confidence": 0.95,
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
    })
    procedure = MemorySchema.model_validate({
        "memory_id": procedure_memory_id,
        "user_id": user_id,
        "memory_type": "procedural",
        "content": "The user follows the service release procedure.",
        "summary": "Release the service.",
        "category": "Procedure",
        "entities": [],
        "relationships": [],
        "procedural_details": {
            "procedure_id": procedure_id,
            "name": "Release the service",
            "purpose": "Deploy a service release",
            "status": "followed",
            "version": 1,
            "steps": [
                {"order": 1, "action": "Run the test suite"},
                {"order": 2, "action": "Build the package"},
                {"order": 3, "action": "Deploy to staging"},
            ],
        },
        "confidence": 0.95,
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
    })

    event_outcome = real_stack.engine.process(event)
    procedure_outcome = real_stack.engine.process(procedure)
    assert event_outcome["status"] == "processed"
    assert procedure_outcome["status"] == "processed"

    for memory_id in (event_memory_id, procedure_memory_id):
        stored = real_stack.database.memories.find_one({
            "user_id": user_id,
            "memory_id": memory_id,
        })
        assert stored is not None
        _drain_target(real_stack, "pinecone", user_id, memory_id)
        _drain_target(real_stack, "neo4j", user_id, memory_id)

    stored_event = real_stack.database.memories.find_one({
        "user_id": user_id,
        "memory_id": event_memory_id,
    })
    stored_procedure = real_stack.database.memories.find_one({
        "user_id": user_id,
        "memory_id": procedure_memory_id,
    })
    assert stored_event["episodic_details"]["event_id"] == event_id
    assert stored_procedure["procedural_details"]["procedure_id"] == procedure_id

    with real_stack.neo4j_driver.session() as session:
        event_graph = session.run(
            "MATCH (m:Memory {user_id: $user_id, memory_id: $memory_id})"
            "-[:DESCRIBES_EVENT]->(e:Event {user_id: $user_id})"
            " MATCH (e)-[:HAS_ACTION]->(a:EventAction {user_id: $user_id})"
            " RETURN e.event_id AS event_id, collect(a.order) AS action_orders",
            user_id=user_id,
            memory_id=event_memory_id,
        ).single()
        assert event_graph is not None
        assert event_graph["event_id"] == event_id
        assert sorted(event_graph["action_orders"]) == [1, 2]

        procedure_graph = session.run(
            "MATCH (m:Memory {user_id: $user_id, memory_id: $memory_id})"
            "-[:DESCRIBES_PROCEDURE]->(p:Procedure {user_id: $user_id})"
            " MATCH (p)-[:HAS_STEP]->(s:ProcedureStep {user_id: $user_id})"
            " RETURN p.procedure_id AS procedure_id, collect(s.order) AS step_orders",
            user_id=user_id,
            memory_id=procedure_memory_id,
        ).single()
        assert procedure_graph is not None
        assert procedure_graph["procedure_id"] == procedure_id
        assert sorted(procedure_graph["step_orders"]) == [1, 2, 3]


def test_real_sentence_save_pipeline_preserves_event_conflicts_and_graph_edges(
    real_stack,
    monkeypatch,
):
    import importlib

    save_module = importlib.import_module("instant_memory.save_mem")
    user_id = real_stack.new_user("sentence-pipeline")
    real_stack.engine._jev_disabled = True

    event_sentence = (
        "The user attended a project review in Seattle on March 14, 2025 "
        "and presented the dashboard."
    )
    cancellation_sentence = (
        "The user did not attend the project review in Seattle on March 14, "
        "2025; the review was cancelled."
    )
    procedure_sentence = (
        "The user follows the service release procedure: run the test suite, "
        "build the package, and deploy to staging."
    )

    event_memory = {
        "memory_type": "episodic",
        "content": event_sentence,
        "summary": "The user attended a project review.",
        "category": "Event",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Seattle", "type": "Location"},
        ],
        "relationships": [],
        "timespan": {"start": "2025-03-14", "end": "2025-03-14"},
        "episodic_details": {
            "event_id": None,
            "participants": ["User"],
            "location": "Seattle",
            "actions": [
                {"order": 1, "action": "Presented the dashboard", "actor": "User"},
            ],
        },
        "confidence": 0.95,
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
    }
    cancellation_memory = {
        **event_memory,
        "content": cancellation_sentence,
        "summary": "The user did not attend the project review; it was cancelled.",
        "episodic_details": {
            "event_id": None,
            "participants": ["User"],
            "location": "Seattle",
            "actions": [
                {"order": 1, "action": "The review was cancelled", "actor": "User"},
            ],
            "outcome": "Cancelled",
        },
    }
    procedure_memory = {
        "memory_type": "procedural",
        "content": procedure_sentence,
        "summary": "Follow the service release procedure.",
        "category": "Procedure",
        "entities": [],
        "relationships": [],
        "procedural_details": {
            "procedure_id": None,
            "name": "Service release",
            "purpose": "Deploy the service to staging",
            "status": "followed",
            "steps": [
                {"order": 1, "action": "Run the test suite"},
                {"order": 2, "action": "Build the package"},
                {"order": 3, "action": "Deploy to staging"},
            ],
        },
        "confidence": 0.95,
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
    }

    def fake_extract(text, *, speaker):
        assert speaker == "user"
        if text == event_sentence:
            return [deepcopy(event_memory)]
        if text == cancellation_sentence:
            return [deepcopy(cancellation_memory)]
        if text == procedure_sentence:
            return [deepcopy(procedure_memory)]
        raise AssertionError("Unexpected integration test input")

    monkeypatch.setattr(save_module, "_start_background_sync", lambda: None)
    monkeypatch.setattr(save_module, "extract_memories", fake_extract)
    monkeypatch.setattr(
        save_module,
        "save_memory_to_engine",
        real_stack.engine.process,
    )

    first_result = save_module.save_memory(user_id, event_sentence)
    second_result = save_module.save_memory(user_id, cancellation_sentence)
    procedure_result = save_module.save_memory(user_id, procedure_sentence)
    assert first_result[0]["status"] == "processed"
    assert second_result[0]["status"] == "processed"
    assert procedure_result[0]["status"] == "processed"

    event_versions = list(real_stack.database.memories.find({
        "user_id": user_id,
        "memory_type": "episodic",
    }))
    assert len(event_versions) == 2
    event_ids = {
        item["episodic_details"]["event_id"] for item in event_versions
    }
    assert len(event_ids) == 1
    event_id = next(iter(event_ids))
    assert event_id.startswith("evt_")

    positive = next(
        item for item in event_versions
        if item["content"] == event_sentence
    )
    negative = next(
        item for item in event_versions
        if item["content"] == cancellation_sentence
    )
    assert any(
        relation["predicate"] == "ATTENDED"
        for relation in positive["relationships"]
    )
    assert any(
        relation["predicate"] == "DID_NOT_ATTEND"
        for relation in negative["relationships"]
    )

    pending_review = real_stack.database.deduplication_reviews.find_one({
        "user_id": user_id,
        "status": "pending",
    })
    assert pending_review is not None
    assert pending_review["memory_id"] in {
        positive["memory_id"], negative["memory_id"]
    }

    procedure_doc = real_stack.database.memories.find_one({
        "user_id": user_id,
        "memory_type": "procedural",
    })
    assert procedure_doc is not None
    procedure_id = procedure_doc["procedural_details"]["procedure_id"]
    assert procedure_id.startswith("proc_")

    all_documents = [*event_versions, procedure_doc]
    for document in all_documents:
        _drain_target(
            real_stack, "pinecone", user_id, document["memory_id"]
        )
        _drain_target(
            real_stack, "neo4j", user_id, document["memory_id"]
        )

    with real_stack.neo4j_driver.session() as session:
        shared_event = session.run(
            "MATCH (m:Memory {user_id: $user_id})-[:DESCRIBES_EVENT]->"
            "(e:Event {user_id: $user_id, event_id: $event_id}) "
            "RETURN count(DISTINCT m.memory_id) AS memory_count",
            user_id=user_id,
            event_id=event_id,
        ).single()
        assert shared_event["memory_count"] == 2

        expected_edges = session.run(
            "MATCH (u:Entity {user_id: $user_id, key: 'user'})"
            "-[:ATTENDED]->(event:Entity {user_id: $user_id, key: 'project review'})"
            " MATCH (event)-[:LOCATED_IN]->"
            "(place:Entity {user_id: $user_id, key: 'seattle'}) "
            "RETURN count(*) AS count",
            user_id=user_id,
        ).single()
        assert expected_edges["count"] == 1

        unsupported_edges = session.run(
            "MATCH (:Entity {user_id: $user_id, key: 'user'})"
            "-[r:WORKS_AT]->(:Entity {user_id: $user_id, key: 'seattle'}) "
            "RETURN count(r) AS count",
            user_id=user_id,
        ).single()
        assert unsupported_edges["count"] == 0

        procedure_graph = session.run(
            "MATCH (m:Memory {user_id: $user_id, memory_id: $memory_id})"
            "-[:DESCRIBES_PROCEDURE]->(p:Procedure {user_id: $user_id})"
            " MATCH (p)-[:HAS_STEP]->(s:ProcedureStep {user_id: $user_id})"
            " RETURN p.procedure_id AS procedure_id, collect(s.order) AS orders",
            user_id=user_id,
            memory_id=procedure_doc["memory_id"],
        ).single()
        assert procedure_graph["procedure_id"] == procedure_id
        assert sorted(procedure_graph["orders"]) == [1, 2, 3]
