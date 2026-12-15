from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from instant_memory.deduplication_engine import (
    DeduplicationEngine,
    DeduplicationDecision,
    EvidenceEvaluation,
    MemoryCandidate,
    MutationPlan,
    Operation,
    _parse_temporal_bound,
    _period,
    _record,
    _fingerprint,
    _explicit_timespan,
    utc_now,
)
from instant_memory.schema import MemorySchema


def _get_path(document, path):
    value = document
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _matches(document, query):
    for key, expected in query.items():
        if key == "$or":
            if not any(_matches(document, branch) for branch in expected):
                return False
            continue
        actual = _get_path(document, key)
        if isinstance(expected, dict):
            for operator, operand in expected.items():
                if operator == "$ne" and actual == operand:
                    return False
                if operator == "$in":
                    values = actual if isinstance(actual, (list, tuple, set)) else [actual]
                    if not any(value in operand for value in values):
                        return False
                if operator == "$lt" and (actual is None or actual >= operand):
                    return False
                if operator == "$gte" and (actual is None or actual < operand):
                    return False
        elif isinstance(actual, (list, tuple, set)):
            if expected not in actual:
                return False
        elif actual != expected:
            return False
    return True


class _Cursor:
    def __init__(self, rows):
        self.rows = rows

    def sort(self, key, direction):
        self.rows.sort(key=lambda row: _get_path(row, key), reverse=direction < 0)
        return self

    def limit(self, count):
        self.rows = self.rows[:count]
        return self

    def __iter__(self):
        return iter(self.rows)


class _Collection:
    def __init__(self, rows=()):
        self.rows = [deepcopy(row) for row in rows]

    def find_one(self, query):
        row = next((row for row in self.rows if _matches(row, query)), None)
        return deepcopy(row) if row is not None else None

    def find(self, query=None, limit=0):
        query = query or {}
        cursor = _Cursor([
            deepcopy(row) for row in self.rows if _matches(row, query)
        ])
        return cursor.limit(limit) if limit else cursor

    def insert_one(self, document):
        self.rows.append(deepcopy(document))

    def update_one(self, query, update, upsert=False):
        row = next((row for row in self.rows if _matches(row, query)), None)
        if row is None and upsert:
            row = deepcopy(query)
            self.rows.append(row)
        if row is None:
            return
        for path, value in update.get("$set", {}).items():
            parts = path.split(".")
            target = row
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = deepcopy(value)
        for path, value in update.get("$setOnInsert", {}).items():
            row.setdefault(path, deepcopy(value))
        for path, value in update.get("$inc", {}).items():
            row[path] = row.get(path, 0) + value
        for path in update.get("$unset", {}):
            row.pop(path, None)

    def replace_one(self, query, replacement, upsert=False):
        row = next((row for row in self.rows if _matches(row, query)), None)
        if row is None:
            if upsert:
                self.rows.append(deepcopy(replacement))
            return
        row.clear()
        row.update(deepcopy(replacement))

    def delete_one(self, query):
        self.rows = [row for row in self.rows if not _matches(row, query)]


def _memory(memory_id, content, *, timespan=None, metadata=None, relationships=None):
    return MemorySchema.model_validate({
        "memory_id": memory_id,
        "user_id": "lifecycle-user",
        "memory_type": "personal",
        "content": content,
        "summary": content,
        "category": "Employment",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Contoso", "type": "Organization"},
        ],
        "relationships": relationships or [],
        "timespan": timespan or {"start": None, "end": None},
        "confidence": 0.8,
        "importance": 0.6,
        "stability": "changing",
        "reusability": "medium",
        "metadata": metadata or {},
    })


def _engine(memories=(), operations=(), journals=()):
    engine = object.__new__(DeduplicationEngine)
    engine.memories = _Collection(memories)
    engine.operations = _Collection(operations)
    engine.journals = _Collection(journals)
    engine.outbox = _Collection()
    engine.reviews = _Collection()
    engine.review_schedule = _Collection()
    engine.memory_usage_events = _Collection()
    engine.jev = None
    engine._jev_disabled = False
    engine.min_confidence = 0.80
    engine.strict_confidence = 0.90
    engine.sync_targets = {"pinecone": False, "neo4j": False}
    return engine


def test_temporal_parser_handles_named_dates_quarters_ranges_and_relative_dates():
    assert _parse_temporal_bound(
        "March 15, 2024", is_end=False
    ) == date(2024, 3, 15)
    assert _parse_temporal_bound(
        "Q1 2024", is_end=True
    ) == date(2024, 3, 31)
    assert _period({"start": "2019 to 2020", "end": None}) == (
        date(2019, 1, 1),
        date(2020, 12, 31),
    )
    assert _parse_temporal_bound(
        "last month",
        is_end=True,
        reference_date=date(2024, 3, 12),
    ) == date(2024, 2, 29)
    assert _period({"start": "2022", "end": None}) == (
        date(2022, 1, 1),
        date.max,
    )
    assert _period({"start": None, "end": "2022"}) == (
        date.min,
        date(2022, 12, 31),
    )


def test_temporal_parser_handles_open_ended_and_natural_language_ranges():
    assert _period({"start": "from March 2024 to January 2025"}) == (
        date(2024, 3, 1),
        date(2025, 1, 31),
    )
    assert _period({"start": "between 2019 and 2020"}) == (
        date(2019, 1, 1),
        date(2020, 12, 31),
    )
    assert _period({"start": "since 2020"}) == (
        date(2020, 1, 1),
        date.max,
    )
    assert _period({"start": "until March 2024"}) == (
        date.min,
        date(2024, 3, 31),
    )
    assert _period(
        {"start": "2022", "end": "present"},
        reference_date=date(2026, 11, 27),
    ) == (date(2022, 1, 1), date(2026, 11, 27))
    assert _period(
        {"start": "for the last 3 months"},
        reference_date=date(2024, 3, 31),
    ) == (date(2023, 12, 31), date(2024, 3, 31))
    assert _period(
        {"start": "past 2 years"},
        reference_date=date(2026, 11, 27),
    ) == (date(2024, 11, 27), date(2026, 11, 27))
    assert _period(
        {"start": "next 2 months"},
        reference_date=date(2024, 3, 31),
    ) == (date(2024, 3, 31), date(2024, 5, 31))


def test_explicit_timespan_fallback_extracts_richer_date_expressions():
    month_range = _explicit_timespan(
        "The user worked at Contoso from March 2019 to January 2021."
    )
    assert month_range == {"start": "March 2019", "end": "January 2021"}
    assert _period(month_range) == (date(2019, 3, 1), date(2021, 1, 31))

    exact_range = _explicit_timespan(
        "The project ran between 15 March 2024 and April 2, 2024."
    )
    assert exact_range == {
        "start": "15 March 2024",
        "end": "April 2, 2024",
    }
    assert _period(exact_range) == (date(2024, 3, 15), date(2024, 4, 2))

    assert _explicit_timespan("The user worked here since 2020.") == {
        "start": "2020",
        "end": None,
    }
    assert _explicit_timespan("The user left in March 2024.") == {
        "start": "March 2024",
        "end": "March 2024",
    }
    assert _explicit_timespan("The user worked there for three years.") is None


def test_temporal_non_overlapping_same_fact_is_not_deduplicated():
    relationship = [{"subject": "User", "predicate": "WORKS_AT", "object": "Contoso"}]
    existing = _memory(
        "old",
        "The user worked at Contoso.",
        timespan={"start": "2019", "end": "2020"},
        relationships=relationship,
    )
    incoming = _memory(
        "new",
        "The user worked at Contoso.",
        timespan={"start": "2022", "end": "2023"},
        relationships=relationship,
    )
    engine = object.__new__(DeduplicationEngine)
    evaluation = engine._evaluate(
        incoming,
        [MemoryCandidate(_record(existing.model_dump(mode="python")), "test")],
    )

    decision = engine._decide(incoming, evaluation)

    assert evaluation.records[0].temporal == 0.0
    assert decision.operation == Operation.COEXIST.value


def test_current_fact_coexists_with_ended_historical_period():
    relationship = [
        {"subject": "User", "predicate": "WORKS_AT", "object": "Contoso"}
    ]
    historical = _memory(
        "historical",
        "The user worked at Contoso from 2020 to 2024.",
        timespan={"start": "2020", "end": "2024"},
        relationships=relationship,
    )
    current = _memory(
        "current",
        "The user currently works at Contoso.",
        relationships=relationship,
    )
    engine = object.__new__(DeduplicationEngine)
    evaluation = engine._evaluate(
        current,
        [MemoryCandidate(_record(historical.model_dump(mode="python")), "test")],
    )

    decision = engine._decide(current, evaluation)

    assert evaluation.records[0].temporal_relation == "later"
    assert evaluation.records[0].contradiction is False
    assert decision.operation == Operation.COEXIST.value


def test_overlapping_period_merge_rewrites_range_and_contained_repeat_is_noop():
    relationship = [
        {"subject": "User", "predicate": "WORKS_AT", "object": "Contoso"}
    ]
    existing = {
        **_memory(
            "existing",
            "The user worked at Contoso from 2019 to 2021.",
            timespan={"start": "2019", "end": "2021"},
            relationships=relationship,
        ).model_dump(mode="python"),
        "revision": 1,
        "status": "active",
        "updated_at": datetime.now(timezone.utc),
    }
    incoming = _memory(
        "incoming",
        "The user worked at Contoso from 2020 to 2024.",
        timespan={"start": "2020", "end": "2024"},
        relationships=relationship,
    )
    engine = _engine(memories=[existing])
    engine._jev_disabled = True
    engine.jev = None
    candidate = MemoryCandidate(_record(existing), "relationship")

    def find_candidates(memory):
        assert memory.memory_id == "incoming"
        return [candidate], []

    engine._find_candidates = find_candidates

    outcome = engine.process(incoming)

    saved = engine.memories.find_one({"memory_id": "existing"})
    assert outcome["result"]["action"] == Operation.MERGE.value
    assert saved["timespan"] == {"start": "2019", "end": "2024"}
    assert saved["content"] == "The user worked at Contoso from 2019 to 2024."
    assert saved["revision"] == 2
    assert len(saved["provenance_history"]) == 2

    repeated = _memory(
        "repeated",
        "The user worked at Contoso from 2019 to 2021.",
        timespan={"start": "2019", "end": "2021"},
        relationships=relationship,
    )
    existing_candidate = MemoryCandidate(_record(saved), "relationship")
    engine._find_candidates = lambda _: ([existing_candidate], [])

    repeated_outcome = engine.process(repeated)

    unchanged = engine.memories.find_one({"memory_id": "existing"})
    assert repeated_outcome["result"]["action"] == Operation.NO_OP.value
    assert unchanged["content"] == "The user worked at Contoso from 2019 to 2024."
    assert unchanged["revision"] == 2
    assert len(unchanged["provenance_history"]) == 2


def test_legacy_repeated_period_sentences_are_repaired_once_for_selected_user():
    duplicated_content = (
        "The user worked at Contoso from 2019 to 2021. "
        "The user worked at Contoso from 2020 to 2024. "
        "The user worked at Contoso from 2019 to 2021."
    )
    legacy = {
        **_memory(
            "legacy",
            duplicated_content,
            timespan={"start": "2019", "end": "2024"},
            metadata={"last_deduplication": {"action": Operation.MERGE.value}},
        ).model_dump(mode="python"),
        "revision": 3,
        "status": "active",
        "updated_at": datetime.now(timezone.utc),
    }
    other_user = {
        **legacy,
        "memory_id": "other-user-memory",
        "user_id": "different-user",
    }
    engine = _engine(memories=[legacy, other_user])

    repaired = engine.repair_legacy_period_merges("lifecycle-user")

    saved = engine.memories.find_one({"memory_id": "legacy"})
    untouched = engine.memories.find_one({"memory_id": "other-user-memory"})
    assert repaired == 1
    assert saved["content"] == "The user worked at Contoso from 2019 to 2024."
    assert saved["revision"] == 4
    assert len(saved["metadata"]["merge_repair_history"]) == 1
    assert untouched["content"] == duplicated_content
    assert engine.repair_legacy_period_merges("lifecycle-user") == 0


def test_complementary_related_facts_can_be_merged_by_jev():
    existing = {
        **_memory(
            "existing",
            "The user is a software developer.",
            relationships=[{
                "subject": "User",
                "predicate": "HAS_ROLE",
                "object": "Software developer",
            }],
        ).model_dump(mode="python"),
        "revision": 1,
        "status": "active",
        "updated_at": datetime.now(timezone.utc),
    }
    incoming = _memory(
        "incoming",
        "The user specializes in Python backend systems as a software developer.",
        relationships=[{
            "subject": "User",
            "predicate": "SPECIALIZES_IN",
            "object": "Python backend systems",
        }],
    )
    engine = _engine(memories=[existing])
    candidate = MemoryCandidate(_record(existing), "structural")

    def find_candidates(memory):
        assert memory.memory_id == "incoming"
        return [candidate], []

    class MergeJev:
        def decide(self, payload):
            assert payload["incoming"]["memory_id"] == "incoming"
            return {
                "action": Operation.MERGE.value,
                "target_memory_id": "existing",
                "confidence": 0.94,
                "explanation": "The occupation and specialization complement each other.",
            }

    engine._find_candidates = find_candidates
    engine.jev = MergeJev()
    engine._jev_disabled = False
    engine.min_confidence = 0.80
    engine.strict_confidence = 0.90
    evidence = engine._evaluate(incoming, [candidate])
    initial_decision = engine._decide(incoming, evidence)
    assert evidence.records[0].complementary_relationships is True
    assert initial_decision.operation == Operation.REVIEW.value
    assert engine._validate_jev_response(
        {
            "action": Operation.MERGE.value,
            "target_memory_id": "existing",
            "confidence": 0.94,
        },
        initial_decision,
        [candidate],
    ) == (True, "")

    outcome = engine.process(incoming)

    merged = engine.memories.find_one({"memory_id": "existing"})
    assert outcome["result"]["action"] == Operation.MERGE.value
    assert "software developer" in merged["content"].lower()
    assert "python backend systems" in merged["content"].lower()
    assert {item["predicate"] for item in merged["relationships"]} == {
        "HAS_ROLE",
        "SPECIALIZES_IN",
    }
    assert len(merged["provenance_history"]) == 2


def test_source_reliability_can_resolve_conflict_when_both_ratings_exist():
    old = _memory(
        "old",
        "The user works at OldCo.",
        relationships=[{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "OldCo",
        }],
    )
    old_document = {
        **old.model_dump(mode="python"),
        "source": old.source.model_copy(update={"reliability": 0.60}).model_dump(
            mode="python"
        ),
        "revision": 1,
        "status": "active",
        "updated_at": datetime.now(timezone.utc),
    }
    incoming = _memory(
        "incoming",
        "The user works at NewCo.",
        relationships=[{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "NewCo",
        }],
    )
    incoming = incoming.model_copy(update={
        "source": incoming.source.model_copy(update={"reliability": 0.90}),
    })
    engine = _engine(memories=[old_document])
    engine._jev_disabled = True
    engine.jev = None
    candidate = MemoryCandidate(_record(old_document), "relationship")

    def find_candidates(memory):
        assert memory.memory_id == "incoming"
        return [candidate], []

    engine._find_candidates = find_candidates
    outcome = engine.process(incoming)

    assert outcome["result"]["action"] == Operation.SUPERSEDE.value
    assert engine.memories.find_one({"memory_id": "old"})["validity"][
        "is_current"
    ] is False


def test_time_bounded_relationship_is_not_duplicate_of_untimed_fact():
    relationship = [
        {"subject": "User", "predicate": "WORKS_AT", "object": "Contoso"}
    ]
    existing = _memory(
        "untimed",
        "The user works at Contoso.",
        relationships=relationship,
    )
    incoming = _memory(
        "historical",
        "The user worked at Contoso from 2019 to 2021.",
        timespan={"start": "2019", "end": "2021"},
        relationships=relationship,
    )
    engine = object.__new__(DeduplicationEngine)
    evaluation = engine._evaluate(
        incoming,
        [MemoryCandidate(_record(existing.model_dump(mode="python")), "relationship")],
    )
    decision = engine._decide(incoming, evaluation)

    assert evaluation.records[0].identity == 0.0
    assert evaluation.records[0].temporal_relation == "unknown"
    assert decision.operation == Operation.CREATE.value


def test_process_recovers_year_range_when_extractor_omits_timespan():
    incoming = _memory(
        "incoming",
        "The user worked at Contoso from 2019 to 2021.",
    )
    engine = _engine()
    engine._jev_disabled = False
    engine.jev = None

    def find_candidates(memory):
        assert memory.memory_id == "incoming"
        return [], []

    engine._find_candidates = find_candidates

    engine.process(incoming)

    saved = engine.memories.find_one({"memory_id": "incoming"})
    assert saved["timespan"] == {"start": "2019", "end": "2021"}


def test_process_recovers_month_range_when_extractor_omits_timespan():
    incoming = _memory(
        "incoming-month-range",
        "The user worked at Contoso from March 2019 to January 2021.",
    )
    engine = _engine()
    engine._jev_disabled = False
    engine.jev = None
    engine._find_candidates = lambda _: ([], [])

    engine.process(incoming)

    saved = engine.memories.find_one({"memory_id": "incoming-month-range"})
    assert saved["timespan"] == {
        "start": "March 2019",
        "end": "January 2021",
    }
    assert saved["source"]["timestamp"] is not None


def test_vector_similarity_is_preserved_and_used_for_paraphrases():
    existing = _memory(
        "existing",
        "The user enjoys reading fantasy books.",
    ).model_dump(mode="python")
    incoming = _memory(
        "incoming",
        "The user likes novels set in fantasy worlds.",
    )
    engine = object.__new__(DeduplicationEngine)
    engine.memories = _Collection([existing])
    engine.candidate_limit = 8
    engine.vector_min_score = 0.0
    engine.embedding_function = lambda text: [float(len(text)), 0.2]

    class _VectorIndex:
        def query(self, **kwargs):
            assert kwargs["top_k"] == 8
            assert kwargs["namespace"] == incoming.user_id
            return {"matches": [{"id": "existing", "score": 0.91}]}

    engine.pinecone = _VectorIndex()

    candidates, errors = engine._find_candidates(incoming)
    evaluation = engine._evaluate(incoming, candidates)
    decision = engine._decide(incoming, evaluation)

    assert errors == []
    assert candidates[0].source == "vector"
    assert candidates[0].score == 0.91
    assert evaluation.records[0].semantic == 0.91
    assert decision.operation == Operation.UPDATE.value


def test_candidate_sources_are_queried_independently_at_their_limit():
    incoming = _memory(
        "incoming",
        "The user works at Contoso.",
        metadata={"fact_key": "employment:contoso"},
        relationships=[{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "Contoso",
        }],
    )
    existing = _memory(
        "existing",
        "The user works at Contoso.",
        metadata={"fact_key": "employment:contoso"},
        relationships=[{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "Contoso",
        }],
    ).model_dump(mode="python")
    existing["fingerprint"] = _fingerprint(incoming).value

    class _TrackingCollection(_Collection):
        def __init__(self, rows):
            super().__init__(rows)
            self.find_queries = []

        def find(self, query=None, limit=0):
            self.find_queries.append(query)
            return super().find(query, limit)

    class _VectorIndex:
        called = False

        def query(self, **_kwargs):
            self.called = True
            return {"matches": []}

    class _GraphSession:
        def __init__(self, calls):
            self.calls = calls

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def run(self, _query, **kwargs):
            self.calls.append(kwargs)
            return []

    class _GraphDriver:
        def __init__(self):
            self.calls = []

        def session(self):
            return _GraphSession(self.calls)

    engine = _engine([existing])
    engine.memories = _TrackingCollection([existing])
    engine.candidate_limit = 1
    engine.vector_min_score = 0.0
    engine.embedding_function = lambda _text: [0.1]
    engine.pinecone = _VectorIndex()
    engine.neo4j = _GraphDriver()

    engine._find_candidates(incoming)

    # Fingerprint, metadata, entity, relationship, and structural lookups.
    assert len(engine.memories.find_queries) == 5
    assert engine.pinecone.called
    assert engine.neo4j.calls[0]["user_id"] == incoming.user_id
    assert engine.neo4j.calls[0]["limit"] == 1


def test_graph_candidate_is_hydrated_from_user_scoped_mongo_record():
    incoming = _memory("incoming", "The user lives in Seattle.")
    existing = _memory(
        "existing",
        "The user lives in Seattle.",
    ).model_dump(mode="python")

    class _GraphSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def run(self, _query, **kwargs):
            assert kwargs["user_id"] == incoming.user_id
            return [{"memory_id": "existing", "relationship_matches": 0}]

    class _GraphDriver:
        def session(self):
            return _GraphSession()

    engine = _engine([existing])
    engine.candidate_limit = 8
    engine.pinecone = None
    engine.embedding_function = None
    engine.neo4j = _GraphDriver()

    candidates, errors = engine._find_candidates(incoming)

    assert errors == []
    assert candidates[0].memory.memory_id == "existing"
    assert candidates[0].source == "structural"
    assert "graph" in candidates[0].metadata["retrieval_sources"]
    assert candidates[0].metadata["backend_evidence"]["neo4j"] == 0.65


def test_candidate_fusion_rewards_cross_source_support_and_balances_sources():
    incoming = _memory(
        "incoming",
        "The user loves fantasy novels.",
        metadata={"fact_key": "preference:reading"},
    )
    memories = [
        _memory(
            "shared",
            "A distinct memory about novels and books.",
            metadata={"fact_key": "preference reading"},
        ).model_dump(mode="python"),
        _memory(
            "mongo-only",
            "The user prefers green tea.",
            metadata={"fact_key": "preference reading"},
        ).model_dump(mode="python"),
        _memory("vector-only", "The user lives in Paris.").model_dump(
            mode="python"
        ),
        _memory("graph-only", "The user has a bicycle.").model_dump(
            mode="python"
        ),
    ]
    for document in memories:
        document["updated_at"] = datetime.now(timezone.utc)

    class _VectorIndex:
        def query(self, **kwargs):
            assert kwargs["namespace"] == incoming.user_id
            return {"matches": [
                {"id": "shared", "score": 0.96},
                {"id": "vector-only", "score": 0.90},
            ]}

    class _GraphSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def run(self, _query, **kwargs):
            assert kwargs["user_id"] == incoming.user_id
            return [
                {"memory_id": "shared", "relationship_matches": 1},
                {"memory_id": "graph-only", "relationship_matches": 0},
            ]

    class _GraphDriver:
        def session(self):
            return _GraphSession()

    engine = _engine(memories)
    engine.candidate_limit = 3
    engine.vector_min_score = 0.0
    engine.embedding_function = lambda _text: [0.1]
    engine.pinecone = _VectorIndex()
    engine.neo4j = _GraphDriver()

    candidates, errors = engine._find_candidates(incoming)
    by_id = {candidate.memory.memory_id: candidate for candidate in candidates}

    assert errors == []
    assert set(by_id) == {"shared", "vector-only", "graph-only"}
    shared = by_id["shared"]
    assert shared.source == "vector"
    assert set(shared.metadata["backend_evidence"]) == {
        "mongodb",
        "pinecone",
        "neo4j",
    }
    assert shared.metadata["fusion_score"] > shared.score


def test_detailed_same_category_fact_updates_existing_core_fact():
    existing = _memory(
        "existing",
        "The user is a software developer.",
        relationships=[],
    )
    incoming = _memory(
        "incoming",
        "The user is a software developer specializing in Python backend systems.",
        relationships=[],
    )
    engine = _engine(memories=[existing.model_dump(mode="python")])
    engine.candidate_limit = 8
    engine.pinecone = None
    engine.embedding_function = None
    engine.vector_min_score = 0.0
    candidates, errors = engine._find_candidates(incoming)
    evidence = engine._evaluate(incoming, candidates)

    decision = engine._decide(incoming, evidence)

    assert errors == []
    assert [candidate.memory.memory_id for candidate in candidates] == ["existing"]
    assert evidence.records[0].content_extension is True
    assert "incoming content extends the existing fact" in evidence.records[0].reasons
    assert decision.operation == Operation.UPDATE.value
    assert decision.target_memory_id == "existing"


def test_detailed_fact_updates_when_extractor_changes_category_and_relationships():
    existing = _memory(
        "existing",
        "The user is a software developer.",
        metadata={},
        relationships=[],
    ).model_copy(update={
        "category": "Occupation",
        "summary": "User's profession as a software developer.",
    })
    incoming = _memory(
        "incoming",
        "The user is a software developer specializing in Python backend systems.",
        metadata={},
        relationships=[{
            "subject": "User",
            "predicate": "SPECIALIZES_IN",
            "object": "Python backend systems",
        }],
    ).model_copy(update={
        "category": "Professional Background",
        "summary": "User is a Python backend developer.",
    })
    engine = _engine(memories=[existing.model_dump(mode="python")])
    engine.candidate_limit = 8
    engine.pinecone = None
    engine.embedding_function = None
    engine.vector_min_score = 0.0

    candidates, errors = engine._find_candidates(incoming)
    evidence = engine._evaluate(incoming, candidates)
    decision = engine._decide(incoming, evidence)

    assert errors == []
    assert [candidate.memory.memory_id for candidate in candidates] == ["existing"]
    assert evidence.records[0].content_extension is True
    assert decision.operation == Operation.UPDATE.value
    assert decision.target_memory_id == "existing"


def test_process_commits_detailed_fact_as_update_across_category_drift():
    existing = _memory(
        "existing",
        "The user is a software developer.",
        relationships=[],
    ).model_copy(update={
        "category": "Occupation",
        "summary": "User's profession as a software developer.",
    }).model_dump(mode="python")
    incoming = _memory(
        "incoming",
        "The user is a software developer specializing in Python backend systems.",
        relationships=[{
            "subject": "User",
            "predicate": "SPECIALIZES_IN",
            "object": "Python backend systems",
        }],
    ).model_copy(update={
        "category": "Professional Background",
        "summary": "User is a Python backend developer.",
    })
    engine = _engine(memories=[existing])
    engine.candidate_limit = 8
    engine.pinecone = None
    engine.embedding_function = None
    engine.vector_min_score = 0.0
    engine._jev_disabled = False
    engine.jev = None
    engine.min_confidence = 0.80
    engine.strict_confidence = 0.90

    outcome = engine.process(incoming)

    saved = engine.memories.find_one({"memory_id": "existing"})
    assert outcome["result"]["action"] == Operation.UPDATE.value
    assert outcome["result"]["target_memory_id"] == "existing"
    assert saved["content"] == incoming.content
    assert saved["revision"] == 2
    assert len(engine.memories.rows) == 1


def test_identical_content_is_duplicate_despite_summary_and_category_drift():
    existing = _memory(
        "existing",
        "The user's name is Alex Rivera.",
        relationships=[],
    ).model_copy(update={
        "category": "Personal Information",
        "summary": "The user's full name is Alex Rivera.",
    })
    incoming = _memory(
        "incoming",
        "The user's name is Alex Rivera.",
        relationships=[],
    ).model_copy(update={
        "category": "Identity",
        "summary": "Alex Rivera is the user's name.",
    })
    engine = _engine(memories=[existing.model_dump(mode="python")])
    engine.candidate_limit = 8
    engine.pinecone = None
    engine.embedding_function = None
    engine.vector_min_score = 0.0
    engine._jev_disabled = False
    engine.jev = None
    engine.min_confidence = 0.80
    engine.strict_confidence = 0.90

    outcome = engine.process(incoming)

    assert outcome["result"]["action"] == Operation.NO_OP.value
    assert outcome["result"]["target_memory_id"] == "existing"
    assert len(engine.memories.rows) == 1


def test_short_similar_fact_does_not_use_content_extension_rule():
    existing = _memory(
        "existing",
        "The user enjoys hiking.",
        relationships=[],
    )
    incoming = _memory(
        "incoming",
        "The user enjoys coding.",
        relationships=[],
    )
    engine = object.__new__(DeduplicationEngine)
    evidence = engine._evaluate(
        incoming,
        [MemoryCandidate(_record(existing.model_dump(mode="python")), "structural")],
    )

    assert evidence.records[0].content_extension is False
    assert "incoming content extends the existing fact" not in evidence.records[0].reasons


def test_dedup_metadata_is_used_as_evidence():
    existing = _memory(
        "old",
        "A collection of landscape images.",
        metadata={"fact_key": "user|owns_photos"},
    )
    incoming = _memory(
        "new",
        "Pictures belong to the user.",
        metadata={"fact_key": "user|owns_photos"},
    )
    engine = object.__new__(DeduplicationEngine)

    evaluation = engine._evaluate(
        incoming,
        [MemoryCandidate(_record(existing.model_dump(mode="python")), "metadata")],
    )
    decision = engine._decide(incoming, evaluation)

    assert "matching metadata fact_key" in evaluation.records[0].reasons
    assert decision.operation == "review"


def test_metadata_fact_key_discovers_candidate_without_text_match():
    existing = _memory(
        "old",
        "A collection of landscape images.",
        metadata={"fact_key": "user owns photos"},
    ).model_dump(mode="python")
    incoming = _memory(
        "new",
        "Pictures belong to the user.",
        metadata={"fact_key": "user|owns_photos"},
    )
    engine = object.__new__(DeduplicationEngine)
    engine.memories = _Collection([existing])
    engine.candidate_limit = 8
    engine.pinecone = None
    engine.embedding_function = None

    candidates, errors = engine._find_candidates(incoming)

    assert errors == []
    assert [(candidate.memory.memory_id, candidate.source) for candidate in candidates] == [
        ("old", "metadata")
    ]


def test_quality_is_recomputed_from_new_evidence():
    quality = DeduplicationEngine._aggregate_quality(
        {
            "confidence": 0.6,
            "importance": 0.4,
            "stability": "stable",
            "reusability": "low",
        },
        {
            "confidence": 0.8,
            "importance": 0.9,
            "stability": "temporary",
            "reusability": "high",
        },
        0.9,
    )

    assert quality == {
        "confidence": 0.672,
        "importance": 0.6,
        "stability": "temporary",
        "reusability": "medium",
    }


def test_review_resolution_no_longer_offers_archive_action():
    existing = {
        **_memory("existing", "The user works at OldCo.").model_dump(mode="python"),
        "revision": 1,
        "status": "active",
        "updated_at": datetime.now(timezone.utc),
    }
    proposed = _memory("proposed", "The user now works at NewCo.")
    engine = _engine(memories=[existing])
    engine.reviews.insert_one({
        "review_id": "review-1",
        "user_id": "lifecycle-user",
        "status": "pending",
        "memory": proposed.model_dump(mode="python"),
    })

    with pytest.raises(ValueError, match="Unsupported review action"):
        engine.resolve_review(
            "lifecycle-user",
            "review-1",
            action="archive",
            target_memory_id="existing",
        )

    assert engine.memories.find_one({"memory_id": "existing"})["status"] == "active"
    assert engine.memories.find_one({"memory_id": "proposed"}) is None
    assert engine.reviews.find_one({"review_id": "review-1"})["status"] == "pending"


def test_legacy_pending_reviews_remain_pending_until_due_for_user():
    first = _memory("first", "The user works at OldCo.")
    second = _memory("second", "The user works at NewCo.")
    engine = _engine()
    created_at = datetime.now(timezone.utc)
    for review_id, memory, next_prompt_at in (
        ("due-review", first, created_at),
        ("deferred-review", second, created_at + timedelta(days=1)),
    ):
        engine.reviews.insert_one({
            "review_id": review_id,
            "user_id": "lifecycle-user",
            "status": "pending",
            "memory": memory.model_dump(mode="python"),
            "next_prompt_at": next_prompt_at,
            "created_at": created_at,
        })

    due = engine.next_due_review("lifecycle-user")

    assert due["review_id"] == "due-review"
    assert engine.reviews.find_one({"review_id": "due-review"})["status"] == "pending"
    assert engine.reviews.find_one({"review_id": "deferred-review"})["status"] == "pending"


def test_skipping_review_defers_it_for_one_day():
    engine = _engine()
    engine.reviews.insert_one({
        "review_id": "review-to-skip",
        "user_id": "lifecycle-user",
        "status": "pending",
        "memory": _memory("proposed", "The user works at NewCo.").model_dump(
            mode="python"
        ),
    })

    next_prompt_at = engine.skip_pending_review(
        "lifecycle-user",
        "review-to-skip",
    )

    review = engine.reviews.find_one({"review_id": "review-to-skip"})
    assert timedelta(hours=23, minutes=59) <= (
        next_prompt_at - review["last_prompted_at"]
    ) <= timedelta(hours=24, minutes=1)
    assert review["next_prompt_at"] == next_prompt_at
    assert review["skip_count"] == 1
    assert engine.next_due_review("lifecycle-user") is None


def test_skipping_high_importance_review_retries_after_one_hour():
    important = {
        **_memory("important-memory", "The user's name is Alex.").model_dump(
            mode="python"
        ),
        "importance": 0.9,
        "status": "active",
    }
    engine = _engine(memories=[important])
    engine.reviews.insert_one({
        "review_id": "important-review",
        "user_id": "lifecycle-user",
        "memory_id": "important-memory",
        "existing_memory_id": "important-memory",
        "status": "pending",
    })

    next_prompt_at = engine.skip_pending_review(
        "lifecycle-user",
        "important-review",
    )

    review = engine.reviews.find_one({"review_id": "important-review"})
    assert timedelta(minutes=59) <= (
        next_prompt_at - review["last_prompted_at"]
    ) <= timedelta(hours=1, minutes=1)
    assert review["status"] == "pending"
    assert review["skip_count"] == 1


def test_expired_review_stays_pending_and_retries_after_queue_cooldown():
    engine = _engine()
    engine.reviews.insert_one({
        "review_id": "expired-review",
        "user_id": "lifecycle-user",
        "status": "pending",
        "memory_id": "incoming",
        "next_prompt_at": utc_now(),
    })

    next_prompt_at = engine.expire_pending_review(
        "lifecycle-user",
        "expired-review",
    )

    review = engine.reviews.find_one({"review_id": "expired-review"})
    assert review["status"] == "pending"
    assert review["last_prompt_outcome"] == "expired"
    assert review["expired_prompt_count"] == 1
    assert timedelta(minutes=59) <= (
        next_prompt_at - review["last_prompted_at"]
    ) <= timedelta(hours=1, minutes=1)


def test_due_review_is_not_delayed_by_a_previous_prompt():
    engine = _engine()
    now = utc_now()
    engine.review_schedule.insert_one({
        "user_id": "lifecycle-user",
        "last_prompted_at": now,
    })
    engine.reviews.insert_one({
        "review_id": "queued-review",
        "user_id": "lifecycle-user",
        "status": "pending",
        "memory_id": "incoming",
        "next_prompt_at": now,
    })

    wait_seconds = engine.seconds_until_next_review("lifecycle-user")

    assert wait_seconds == 0
    assert engine.next_due_review("lifecycle-user")["review_id"] == (
        "queued-review"
    )


def test_review_snapshots_are_compacted_to_memory_ids():
    earlier = {
        **_memory(
            "earlier-memory",
            "The user works at Microsoft.",
            relationships=[{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Microsoft",
            }],
        ).model_dump(mode="python"),
        "revision": 1,
        "status": "active",
    }
    newer = {
        **_memory(
            "newer-memory",
            "The user works at Google.",
            relationships=[{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Google",
            }],
        ).model_dump(mode="python"),
        "revision": 1,
        "status": "active",
    }
    created_at = utc_now() - timedelta(minutes=5)
    legacy_review = {
        "review_id": "legacy-review",
        "user_id": "lifecycle-user",
        "memory": _memory(
            "newer-memory",
            "The user works at Google.",
        ).model_dump(mode="python"),
        "existing_memory": earlier,
        "target_memory_id": "earlier-memory",
        "status": "pending",
        "created_at": created_at,
        "next_prompt_at": created_at + timedelta(hours=1),
    }
    engine = _engine(memories=[earlier, newer])
    engine.reviews.insert_one(legacy_review)
    engine.review_schedule.insert_one({
        "user_id": "lifecycle-user",
        "last_prompted_at": created_at,
    })

    engine.analyze_existing_memories("lifecycle-user")

    saved = engine.reviews.find_one({"review_id": "legacy-review"})
    assert saved["memory_id"] == "newer-memory"
    assert saved["existing_memory_id"] == "earlier-memory"
    assert "memory" not in saved
    assert "existing_memory" not in saved
    assert saved["next_prompt_at"] == created_at


def test_invalid_other_answer_is_delayed_then_suppressed_for_a_day():
    engine = _engine()
    engine.reviews.insert_one({
        "review_id": "invalid-review",
        "user_id": "lifecycle-user",
        "status": "pending",
        "memory": _memory("proposed", "The user works at NewCo.").model_dump(
            mode="python"
        ),
    })

    first_retry = engine.defer_invalid_review_answer(
        "lifecycle-user",
        "invalid-review",
    )
    second_retry = engine.defer_invalid_review_answer(
        "lifecycle-user",
        "invalid-review",
    )

    review = engine.reviews.find_one({"review_id": "invalid-review"})
    assert timedelta(minutes=59) <= (
        first_retry - utc_now()
    ) <= timedelta(hours=1, minutes=1)
    assert timedelta(hours=23, minutes=59) <= (
        second_retry - utc_now()
    ) <= timedelta(hours=24, minutes=1)
    assert review["status"] == "pending"
    assert review["invalid_other_count"] == 2
    assert review["next_prompt_at"] == second_retry


def test_memory_use_counter_is_idempotent_and_limited_to_thirty_days():
    memory = _memory("used-memory", "The user works at Contoso.")
    engine = _engine(memories=[{
        **memory.model_dump(mode="python"),
        "status": "active",
    }])

    assert engine.record_memory_use(
        "lifecycle-user", "used-memory", event_id="use-1"
    ) == 1
    assert engine.record_memory_use(
        "lifecycle-user", "used-memory", event_id="use-1"
    ) == 1
    assert engine.record_memory_use(
        "lifecycle-user", "used-memory", event_id="use-2"
    ) == 2
    engine.memory_usage_events.insert_one({
        "event_id": "old-use",
        "user_id": "lifecycle-user",
        "memory_id": "used-memory",
        "occurred_at": utc_now() - timedelta(days=31),
    })

    assert engine._memory_use_count("lifecycle-user", "used-memory") == 2


def test_important_review_is_prioritized_without_usage_events():
    important = {
        **_memory("frequent-memory", "The user works at Contoso.").model_dump(
            mode="python"
        ),
        "importance": 0.9,
        "status": "active",
    }
    ordinary = {
        **_memory("ordinary-memory", "The user works at Fabrikam.").model_dump(
            mode="python"
        ),
        "status": "active",
    }
    engine = _engine(memories=[important, ordinary])
    now = utc_now()
    engine.reviews.insert_one({
        "review_id": "ordinary-review",
        "user_id": "lifecycle-user",
        "status": "pending",
        "memory": ordinary,
        "existing_memory": ordinary,
        "created_at": now,
        "next_prompt_at": now,
    })
    engine.reviews.insert_one({
        "review_id": "important-review",
        "user_id": "lifecycle-user",
        "status": "pending",
        "memory": ordinary,
        "existing_memory": important,
        "target_memory_id": "frequent-memory",
        "created_at": now + timedelta(seconds=1),
        "next_prompt_at": now,
    })

    assert engine.next_due_review("lifecycle-user")["review_id"] == (
        "important-review"
    )
    engine.skip_pending_review("lifecycle-user", "important-review")
    assert engine.next_due_review("lifecycle-user")["review_id"] == (
        "ordinary-review"
    )


def test_legacy_conflict_uses_jev_before_opening_manual_review():
    relationship = [{
        "subject": "User",
        "predicate": "WORKS_AT",
        "object": "Microsoft",
    }]
    earlier = {
        **_memory(
            "earlier-job",
            "The user works at Microsoft.",
            relationships=relationship,
        ).model_dump(mode="python"),
        "revision": 1,
        "status": "active",
        "updated_at": utc_now(),
    }
    newer = {
        **_memory(
            "newer-job",
            "The user works at Google.",
            relationships=[{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Google",
            }],
        ).model_dump(mode="python"),
        "revision": 1,
        "status": "active",
        "updated_at": utc_now(),
    }
    engine = _engine(memories=[earlier, newer])

    class ConfidentJev:
        def decide(self, payload):
            assert payload["incoming"]["memory_id"] == "newer-job"
            return {
                "action": Operation.CREATE.value,
                "confidence": 0.95,
                "explanation": "Preserve both statements.",
            }

    engine.jev = ConfidentJev()

    result = engine.analyze_existing_memories("lifecycle-user")

    review = engine.reviews.find_one({
        "review_id": "legacy:newer-job:earlier-job",
    })
    assert result["created_reviews"] == 0
    assert review["status"] == "resolved"
    assert review["resolved_by"] == "automatic_jev"
    assert review["action"] == Operation.KEEP_BOTH.value


def test_pending_fact_match_requires_same_text_and_temporal_range():
    relationship = [
        {"subject": "User", "predicate": "WORKS_AT", "object": "Contoso"}
    ]
    proposed = _memory(
        "proposed",
        "The user worked at Contoso from 2019 to 2021.",
        timespan={"start": "2019", "end": "2021"},
        relationships=relationship,
    )
    different_period = _memory(
        "different-period",
        "The user worked at Contoso from 2020 to 2024.",
        timespan={"start": "2020", "end": "2024"},
        relationships=relationship,
    )

    assert not DeduplicationEngine._review_fact_matches(
        different_period,
        proposed.model_dump(mode="python"),
    )
    assert DeduplicationEngine._review_fact_matches(
        proposed,
        proposed.model_dump(mode="python"),
    )


def test_explicit_correction_queries_only_reviews_for_superseded_memory():
    engine = _engine()
    engine.reviews = _Collection([
        {
            "review_id": "matching-review",
            "user_id": "lifecycle-user",
            "status": "pending",
            "target_memory_id": "superseded-memory",
        },
        {
            "review_id": "unrelated-review",
            "user_id": "lifecycle-user",
            "status": "pending",
            "target_memory_id": "other-memory",
        },
    ])
    find_queries = []
    original_find = engine.reviews.find

    def tracking_find(query=None, limit=0):
        find_queries.append(query)
        return original_find(query, limit)

    engine.reviews.find = tracking_find
    resolved = []
    engine.resolve_review = lambda user_id, review_id, **kwargs: resolved.append(
        (user_id, review_id, kwargs)
    )

    engine._resolve_pending_after_correction(
        "lifecycle-user",
        "superseded-memory",
    )

    assert find_queries == [{
        "user_id": "lifecycle-user",
        "status": "pending",
        "target_memory_id": "superseded-memory",
    }]
    assert [item[1] for item in resolved] == ["matching-review"]
    assert resolved[0][2] == {
        "action": "reject_incoming",
        "resolved_by": "automatic_correction",
    }


def test_memory_listing_keeps_superseded_history_and_hides_legacy_archives():
    now = datetime.now(timezone.utc)
    superseded = {
        **_memory("superseded", "The user worked at OldCo.").model_dump(mode="python"),
        "status": "active",
        "validity": {
            "is_current": False,
            "valid_until": now,
        },
        "updated_at": now,
    }
    legacy_archived = {
        **_memory("legacy-archived", "The user enjoyed old hobby.").model_dump(mode="python"),
        "status": "archived",
        "updated_at": now,
    }
    engine = _engine(memories=[superseded, legacy_archived])

    memories = engine.list_memories("lifecycle-user")

    assert [memory["memory_id"] for memory in memories] == ["superseded"]
    assert memories[0]["validity"]["is_current"] is False


def test_unresolved_conflict_is_saved_and_queued_for_user_review():
    relationship = [
        {"subject": "User", "predicate": "WORKS_AT", "object": "OldCo"}
    ]
    existing = {
        **_memory(
            "existing",
            "The user works at OldCo.",
            relationships=relationship,
        ).model_dump(mode="python"),
        "revision": 1,
        "status": "active",
        "updated_at": datetime.now(timezone.utc),
    }
    incoming = _memory(
        "incoming",
        "The user works at NewCo.",
        relationships=[{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "NewCo",
        }],
    )
    engine = _engine(memories=[existing])
    engine._jev_disabled = True
    engine.jev = None
    candidate = MemoryCandidate(_record(existing), "relationship")

    def find_candidates(memory):
        assert memory.memory_id == "incoming"
        return [candidate], []

    engine._find_candidates = find_candidates

    outcome = engine.process(incoming)

    review = engine.reviews.find_one({"review_id": outcome["operation_id"]})
    saved = engine.memories.find_one({"memory_id": "incoming"})
    assert outcome["result"]["action"] == Operation.NEEDS_REVIEW.value
    assert outcome["result"]["conflict_resolution"]["conflict_type"] == (
        "potentially_single_valued"
    )
    assert review["decision"] == Operation.NEEDS_REVIEW.value
    assert review["target_memory_id"] == "existing"
    assert review["memory_id"] == "incoming"
    assert review["existing_memory_id"] == "existing"
    assert "memory" not in review
    assert "existing_memory" not in review
    assert review["status"] == "pending"
    assert review["next_prompt_at"] is not None
    assert saved["metadata"]["conflict_resolution"]["action"] == (
        Operation.NEEDS_REVIEW.value
    )
    assert engine.memories.find_one({"memory_id": "existing"})["revision"] == 1
    assert engine.operations.find_one({"_id": outcome["operation_id"]})["state"] == "COMPLETED"
    assert engine.journals.find_one({
        "operation_id": outcome["operation_id"],
    })["state"] == "COMPLETED"


def test_process_does_not_repeat_an_incomplete_operation():
    operation = {
        "_id": "existing-operation",
        "user_id": "lifecycle-user",
        "idempotency_key": "incoming",
        "state": "ANALYZING",
    }
    engine = _engine(operations=[operation])
    engine._resolve_pending_from_exact_fact = lambda _memory: pytest.fail(
        "replayed operation must not perform side effects"
    )

    outcome = engine.process(_memory("incoming", "The user lives in Seattle."))

    assert outcome == {
        "status": "already_processing",
        "state": "ANALYZING",
        "operation_id": "existing-operation",
    }
    assert len(engine.operations.rows) == 1


def test_process_duplicate_key_race_returns_winning_operation():
    from pymongo.errors import DuplicateKeyError

    winning_operation = {
        "_id": "winning-operation",
        "user_id": "lifecycle-user",
        "idempotency_key": "incoming",
        "state": "ANALYZING",
    }

    class _RacingOperations(_Collection):
        def __init__(self):
            super().__init__()
            self.insert_attempts = 0

        def insert_one(self, _document):
            self.insert_attempts += 1
            self.rows.append(deepcopy(winning_operation))
            raise DuplicateKeyError("concurrent idempotency key")

    engine = _engine()
    engine.operations = _RacingOperations()
    engine._resolve_pending_from_exact_fact = lambda _memory: pytest.fail(
        "losing operation must not perform side effects"
    )

    outcome = engine.process(_memory("incoming", "The user lives in Seattle."))

    assert outcome["status"] == "already_processing"
    assert outcome["operation_id"] == "winning-operation"
    assert engine.operations.insert_attempts == 1
    assert len(engine.operations.rows) == 1


def test_jev_validation_warning_hides_internal_ids_and_model_details(caplog):
    existing = _memory(
        "private-existing-id",
        "The user works at OldCo.",
        relationships=[{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "OldCo",
        }],
    ).model_dump(mode="python")
    incoming = _memory(
        "private-incoming-id",
        "The user works at NewCo.",
        relationships=[{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "NewCo",
        }],
    )
    engine = _engine([existing])
    candidate = MemoryCandidate(_record(existing), "relationship")
    decision = engine._decide(
        incoming,
        engine._evaluate(incoming, [candidate]),
    )

    class InvalidJev:
        def decide(self, _payload):
            return {
                "action": Operation.SUPERSEDE.value,
                "target_memory_id": "unrelated-private-id",
                "confidence": 0.95,
            }

    engine.jev = InvalidJev()
    engine._jev_disabled = False

    with caplog.at_level("WARNING", logger="instant_memory.deduplication"):
        result = engine._jev_existing_pair_decision(
            incoming,
            existing,
            decision,
        )

    assert result is None
    assert "user review" in caplog.text
    assert "private-incoming-id" not in caplog.text
    assert "unrelated-private-id" not in caplog.text
    assert "outside the candidate set" not in caplog.text


def test_low_confidence_jev_response_is_queued_for_user_review():
    existing = {
        **_memory("existing", "The user enjoys reading fantasy books.").model_dump(
            mode="python"
        ),
        "revision": 1,
        "status": "active",
        "updated_at": datetime.now(timezone.utc),
    }
    incoming = _memory("incoming", "The user likes fantasy novels.")
    engine = _engine(memories=[existing])
    candidate = MemoryCandidate(_record(existing), "test")

    def find_candidates(memory):
        assert memory.memory_id == "incoming"
        return [candidate], []

    def evaluate(memory, candidates):
        assert candidates == [candidate]
        return EvidenceEvaluation(memory.memory_id, (), requires_escalation=True)

    def decide(memory, evaluation):
        return DeduplicationDecision(
            decision_id="decision-review",
            user_id=memory.user_id,
            operation=Operation.REVIEW.value,
            source_memory_ids=("existing",),
            target_memory_id="existing",
            explanation="Evidence is ambiguous.",
            evidence=evaluation.records,
            confidence=0.70,
            jev_escalated=evaluation.requires_escalation,
            reversible=True,
            mutation_plan=MutationPlan(
                Operation.REVIEW.value, ("existing",), "existing"
            ),
        )

    class LowConfidenceJev:
        def decide(self, payload):
            assert payload["incoming"]["memory_id"] == "incoming"
            return {
                "action": Operation.CONFLICT.value,
                "target_memory_id": "existing",
                "confidence": 0.62,
                "explanation": "JEv is uncertain.",
            }

    engine._find_candidates = find_candidates
    engine._evaluate = evaluate
    engine._decide = decide
    engine.jev = LowConfidenceJev()
    engine._jev_disabled = False
    engine.min_confidence = 0.80
    engine.strict_confidence = 0.90

    outcome = engine.process(incoming)

    review = engine.reviews.find_one({"review_id": outcome["operation_id"]})
    saved = engine.memories.find_one({"memory_id": "incoming"})
    assert outcome["result"]["action"] == Operation.NEEDS_REVIEW.value
    assert review["status"] == "pending"
    assert "requires user review" in review["explanation"]
    assert review["jev_confidence"] == 0.62
    assert saved["metadata"]["conflict_resolution"]["confidence"] == 0.70
    assert saved["metadata"]["conflict_resolution"]["jev_confidence"] == 0.62
    assert engine.memories.find_one({"memory_id": "existing"})["revision"] == 1


def test_confident_jev_update_still_updates_candidate_without_auto_review():
    relationship = [{"subject": "User", "predicate": "LIKES", "object": "Reading"}]
    existing = {
        **_memory(
            "existing",
            "The user likes reading.",
            relationships=relationship,
        ).model_dump(mode="python"),
        "revision": 1,
        "status": "active",
        "updated_at": datetime.now(timezone.utc),
    }
    incoming = _memory(
        "incoming",
        "The user likes reading fantasy books.",
        relationships=relationship,
    )
    engine = _engine(memories=[existing])
    candidate = MemoryCandidate(_record(existing), "test")

    def find_candidates(memory):
        assert memory.memory_id == "incoming"
        return [candidate], []

    original_evaluate = engine._evaluate

    def evaluate(memory, candidates):
        assert candidates == [candidate]
        return original_evaluate(memory, candidates)

    def decide(memory, evaluation):
        return DeduplicationDecision(
            decision_id="decision-review",
            user_id=memory.user_id,
            operation=Operation.REVIEW.value,
            source_memory_ids=("existing",),
            target_memory_id="existing",
            explanation="Evidence is ambiguous.",
            evidence=evaluation.records,
            confidence=0.70,
            jev_escalated=True,
            reversible=True,
            mutation_plan=MutationPlan(
                Operation.REVIEW.value, ("existing",), "existing"
            ),
        )

    class ConfidentJev:
        def decide(self, payload):
            assert payload["incoming"]["memory_id"] == "incoming"
            return {
                "action": Operation.UPDATE.value,
                "target_memory_id": "existing",
                "confidence": 0.93,
                "explanation": "Same preference with added detail.",
            }

    engine._find_candidates = find_candidates
    engine._evaluate = evaluate
    engine._decide = decide
    engine.jev = ConfidentJev()
    engine._jev_disabled = False
    engine.min_confidence = 0.80
    engine.strict_confidence = 0.90

    outcome = engine.process(incoming)

    updated = engine.memories.find_one({"memory_id": "existing"})
    assert outcome["result"]["action"] == Operation.UPDATE.value
    assert updated["revision"] == 2
    assert updated["content"] == incoming.content
    assert engine.reviews.find_one({"review_id": outcome["operation_id"]}) is None


def test_review_resolution_update_commits_revision_and_audit_trail():
    relationship = [{"subject": "User", "predicate": "WORKS_AT", "object": "Contoso"}]
    target = {
        **_memory(
            "existing",
            "The user works at Contoso.",
            relationships=relationship,
        ).model_dump(mode="python"),
        "revision": 1,
        "status": "active",
        "updated_at": datetime.now(timezone.utc),
    }
    proposed = _memory(
        "proposed",
        "The user works at Contoso as a project lead.",
        relationships=relationship,
    )
    engine = _engine(memories=[target])
    engine.reviews.insert_one({
        "review_id": "review-update",
        "user_id": "lifecycle-user",
        "status": "pending",
        "memory": proposed.model_dump(mode="python"),
    })

    outcome = engine.resolve_review(
        "lifecycle-user",
        "review-update",
        action="update",
        target_memory_id="existing",
    )

    updated = engine.memories.find_one({"memory_id": "existing"})
    assert outcome["status"] == "resolved"
    assert updated["revision"] == 2
    assert updated["content"] == proposed.content
    assert engine.journals.find_one({
        "operation_id": outcome["result"]["operation_id"],
    })["state"] == "COMPLETED"


def test_recovery_replays_desired_snapshot_and_rollback_removes_partial_create():
    original = {
        **_memory("existing", "The user likes swimming.").model_dump(mode="python"),
        "revision": 1,
        "status": "active",
    }
    desired = {
        **original,
        "content": "Fully updated",
        "revision": 2,
        "metadata": {"last_deduplication": {"operation_id": "resume-op"}},
    }
    op_id = "resume-op"
    rollback_id = "rollback-op"
    operations = [
        {"_id": op_id, "state": "RECOVERY_REQUIRED", "updated_at": datetime.now(timezone.utc)},
        {"_id": rollback_id, "state": "RECOVERY_REQUIRED", "updated_at": datetime.now(timezone.utc)},
    ]
    journals = [
        {
            "operation_id": op_id,
            "user_id": "lifecycle-user",
            "changed_memory_ids": ["existing"],
            "created_memory_ids": [],
            "originals": [original],
            "desired_documents": [desired],
        },
        {
            "operation_id": rollback_id,
            "user_id": "lifecycle-user",
            "changed_memory_ids": ["existing", "new-memory"],
            "created_memory_ids": ["new-memory"],
            "originals": [original],
            "desired_documents": [{
                **original,
                "content": "Rolled back",
                "revision": 2,
                "metadata": {"last_deduplication": {"operation_id": rollback_id}},
            }],
        },
    ]
    resume_engine = _engine(
        memories=[original],
        operations=operations[:1],
        journals=journals[:1],
    )
    rollback_engine = _engine(
        memories=[{
            **original,
            "content": "Rolled back",
            "revision": 2,
            "metadata": {"last_deduplication": {"operation_id": rollback_id}},
        }, {
            **_memory(
                "new-memory",
                "Partially inserted",
                metadata={"last_deduplication": {"operation_id": rollback_id}},
            ).model_dump(mode="python"),
            "status": "active",
        }],
        operations=operations,
        journals=journals[1:],
    )

    resumed = resume_engine.recover(op_id, action="resume")
    assert resumed.recovered is True
    assert resume_engine.memories.find_one({"memory_id": "existing"})["content"] == "Fully updated"
    assert resume_engine.operations.find_one({"_id": op_id})["state"] == "COMPLETED"

    rolled_back = rollback_engine.recover(rollback_id, action="rollback")
    assert rolled_back.recovered is True
    restored = rollback_engine.memories.find_one({"memory_id": "existing"})
    assert restored["content"] == original["content"]
    assert restored["revision"] == 3
    assert restored["metadata"]["recovery_rollback"]["operation_id"] == rollback_id
    assert rollback_engine.memories.find_one({"memory_id": "new-memory"}) is None
    assert rollback_engine.operations.find_one({"_id": rollback_id})["state"] == "RESTORED"


def test_recovery_never_overwrites_a_newer_memory_revision():
    original = {
        **_memory("existing", "The user likes swimming.").model_dump(mode="python"),
        "revision": 1,
        "status": "active",
    }
    newer = {
        **original,
        "content": "The user now prefers cycling.",
        "revision": 3,
        "metadata": {"last_deduplication": {"operation_id": "later-operation"}},
    }
    desired = {
        **original,
        "content": "The user likes hiking.",
        "revision": 2,
        "metadata": {"last_deduplication": {"operation_id": "interrupted-operation"}},
    }
    engine = _engine(
        memories=[newer],
        operations=[{
            "_id": "interrupted-operation",
            "state": "RECOVERY_REQUIRED",
        }],
        journals=[{
            "operation_id": "interrupted-operation",
            "user_id": "lifecycle-user",
            "changed_memory_ids": ["existing"],
            "created_memory_ids": [],
            "originals": [original],
            "desired_documents": [desired],
        }],
    )

    outcome = engine.recover("interrupted-operation", action="resume")

    assert outcome.recovered is False
    assert "newer or different revision" in outcome.reason
    assert engine.memories.find_one({"memory_id": "existing"})["content"] == newer["content"]
    assert engine.journals.find_one({
        "operation_id": "interrupted-operation",
    })["recovery_conflict"]["memory_id"] == "existing"


def test_automatic_recovery_only_processes_stale_operations():
    now = datetime.now(timezone.utc)
    stale_id = "stale"
    recent_id = "recent"
    operations = [
        {
            "_id": stale_id,
            "state": "COMMITTING",
            "updated_at": now - timedelta(minutes=10),
        },
        {
            "_id": recent_id,
            "state": "COMMITTING",
            "updated_at": now,
        },
    ]
    journals = [{
        "operation_id": stale_id,
        "user_id": "lifecycle-user",
        "changed_memory_ids": [],
        "created_memory_ids": [],
        "originals": [],
        "desired_documents": [],
    }]
    engine = _engine(operations=operations, journals=journals)

    result = engine.recover_incomplete_operations(stale_after_seconds=300)

    assert result == {"recovered": 1, "failed": 0}
    assert engine.operations.find_one({"_id": stale_id})["state"] == "RESTORED"
    assert engine.operations.find_one({"_id": recent_id})["state"] == "COMMITTING"


def test_stale_legacy_sync_operation_reconciles_current_mongo_state():
    now = datetime.now(timezone.utc)
    memory = {
        **_memory("legacy-memory", "The user learned Python.").model_dump(mode="python"),
        "status": "active",
        "revision": 2,
    }
    engine = _engine(
        memories=[memory],
        operations=[{
            "_id": "legacy-operation",
            "state": "SYNC_PENDING",
            "updated_at": now - timedelta(minutes=10),
        }],
        journals=[{
            "operation_id": "legacy-operation",
            "user_id": "lifecycle-user",
            "memory_ids": ["legacy-memory"],
            "originals": [],
        }],
    )
    engine.outbox.insert_one({
        "operation_id": "legacy-operation",
        "user_id": "lifecycle-user",
        "memory_id": "legacy-memory",
        "operation": "upsert",
    })

    outcome = engine.recover_incomplete_operations(stale_after_seconds=300)

    assert outcome == {"recovered": 1, "failed": 0}
    assert engine.operations.find_one({"_id": "legacy-operation"})["state"] == "COMPLETED"
    assert engine.outbox.find_one({
        "operation_id": "legacy-operation",
    })["pinecone"]["status"] == "pending"


def test_concurrent_operation_completion_is_idempotent():
    class _CompletionRaceCollection(_Collection):
        def update_one(self, query, update, upsert=False):
            if query.get("state") == "SYNC_PENDING":
                row = next(
                    row for row in self.rows if row["_id"] == query["_id"]
                )
                row["state"] = "COMPLETED"
                row["completed_at"] = datetime.now(timezone.utc)
                row.setdefault("state_history", []).append({
                    "state": "COMPLETED",
                    "at": datetime.now(timezone.utc),
                })
                return SimpleNamespace(matched_count=0)
            super().update_one(query, update, upsert=upsert)
            return SimpleNamespace(matched_count=1)

    engine = _engine(
        operations=[{
            "_id": "concurrent-operation",
            "state": "SYNC_PENDING",
            "state_history": [{"state": "SYNC_PENDING"}],
        }],
        journals=[{
            "operation_id": "concurrent-operation",
            "state": "SYNC_PENDING",
            "state_history": [{"state": "SYNC_PENDING"}],
        }],
    )
    engine.operations = _CompletionRaceCollection(engine.operations.rows)

    engine._finish_operation("concurrent-operation")

    operation = engine.operations.find_one({"_id": "concurrent-operation"})
    journal = engine.journals.find_one({
        "operation_id": "concurrent-operation",
    })
    assert operation["state"] == "COMPLETED"
    assert [entry["state"] for entry in operation["state_history"]] == [
        "SYNC_PENDING",
        "COMPLETED",
    ]
    assert journal["state"] == "COMPLETED"
    assert [entry["state"] for entry in journal["state_history"]] == [
        "SYNC_PENDING",
        "COMPLETED",
    ]
