from instant_memory.deduplication_engine import (
    DeduplicationEngine,
    MemoryCandidate,
    _record,
    _opposite_predicate,
    normalize_relationship_predicate,
    _metadata_fact_key,
    _dedup_predicate,
    _is_explicit_correction,
)
from instant_memory.memory_integrity_engine import MemoryIntegrityEngine
from instant_memory.identity_resolution import assign_typed_identity
from instant_memory.schema import MemorySchema


def test_relationship_polarity_normalization_is_open_vocabulary():
    assert _opposite_predicate("FAVORITE_LANGUAGE") == "NOT_FAVORITE_LANGUAGE"
    assert _opposite_predicate("NOT_FAVORITE_LANGUAGE") == "FAVORITE_LANGUAGE"
    assert normalize_relationship_predicate("does_not_use") == "NOT_USES"
    assert normalize_relationship_predicate("does_not_participate_in") == "NOT_PARTICIPATED_IN"


def test_event_identity_uses_extractor_label_without_fixed_event_nouns():
    memory = {
        "memory_type": "episodic",
        "content": "The user attended a cross-team architecture forum.",
        "summary": "Cross-team architecture forum",
        "timespan": {"start": "2026-12-16", "end": "2026-12-16"},
        "episodic_details": {
            "participants": ["User"],
            "location": None,
            "context": "Cross-team architecture forum",
        },
        "metadata": {"event_name": "Cross-team architecture forum"},
    }

    result = assign_typed_identity(memory, user_id="event-identity-test")

    assert result["episodic_details"]["event_id"].startswith("evt_")
    assert result["metadata"]["identity_resolution"]["status"] == "generated"


def make_age_memory(memory_id: str, age: int) -> MemorySchema:
    return MemorySchema.model_validate({
        "memory_id": memory_id,
        "user_id": "age-test-user",
        "memory_type": "personal",
        "content": f"The user is {age} years old.",
        "summary": f"User age {age}",
        "category": "Personal Information",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": str(age), "type": "Age"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "HAS_AGE",
            "object": str(age),
        }],
        "confidence": 0.95,
        "importance": 0.9,
        "stability": "changing",
        "reusability": "high",
    })


def decide_age(incoming, existing):
    engine = object.__new__(DeduplicationEngine)
    candidate = MemoryCandidate(
        _record(existing.model_dump(mode="python")),
        "age-regression-test",
    )
    evidence = engine._evaluate(incoming, [candidate])
    return engine._decide(incoming, evidence)


def test_age_does_not_match_name_as_a_review_candidate():
    incoming = make_age_memory("age-24", 24)
    existing = MemorySchema.model_validate({
        "memory_id": "user-name-alex",
        "user_id": "age-test-user",
        "memory_type": "personal",
        "content": "The user's name is Alex.",
        "summary": "User's name is Alex",
        "category": "Personal Information",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Alex", "type": "Person"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "HAS_NAME",
            "object": "Alex",
        }],
        "confidence": 0.99,
        "importance": 0.7,
        "stability": "stable",
        "reusability": "high",
    })
    engine = object.__new__(DeduplicationEngine)
    candidate = MemoryCandidate(
        _record(existing.model_dump(mode="python")),
        "vector",
        0.875,
    )

    evaluation = engine._evaluate(incoming, [candidate])
    decision = engine._decide(incoming, evaluation)

    assert evaluation.records[0].semantic >= 0.80
    assert evaluation.records[0].structural == 0.0
    assert not evaluation.records[0].complementary_relationships
    assert decision.operation == "new"
    assert decision.target_memory_id is None


def test_different_ages_are_not_duplicates():
    old = make_age_memory("age-18", 18)
    new = make_age_memory("age-19", 19)
    decision = decide_age(new, old)
    assert decision.operation not in {"duplicate", "no_op"}


def test_age_numeric_and_natural_language_objects_are_the_same_fact():
    incoming = make_age_memory("age-26-numeric", 26)
    existing_data = make_age_memory("age-26-natural", 26).model_dump(mode="python")
    existing_data["relationships"] = [{
        "subject": "User",
        "predicate": "HAS_AGE",
        "object": "26 years old",
    }]
    existing_data["entities"] = [
        {"name": "User", "type": "Person"},
        {"name": "26 years old", "type": "Age"},
    ]
    # Re-validate the modified data so Pydantic constructs nested schema models.
    existing = MemorySchema.model_validate(existing_data)
    engine = object.__new__(DeduplicationEngine)
    evaluation = engine._evaluate(
        incoming,
        [MemoryCandidate(_record(existing.model_dump(mode="python")), "regression-test")],
    )
    decision = engine._decide(incoming, evaluation)
    assert evaluation.records[0].contradiction is False
    assert evaluation.records[0].identity == 1.0
    assert decision.operation == "duplicate"
    assert decision.target_memory_id == existing.memory_id


def make_semantic_memory(memory_id: str, content: str, subject: str, predicate: str, object_: str) -> MemorySchema:
    return MemorySchema.model_validate({
        "memory_id": memory_id,
        "user_id": "semantic-test-user",
        "memory_type": "semantic",
        "content": content,
        "summary": content,
        "category": "Programming Languages",
        "entities": [
            {"name": subject, "type": "Concept"},
            {"name": object_, "type": "Concept"},
        ],
        "relationships": [{
            "subject": subject,
            "predicate": predicate,
            "object": object_,
        }],
        "confidence": 0.99,
        "importance": 0.7,
        "stability": "stable",
        "reusability": "high",
    })


class _LimitedCursor(list):
    def limit(self, count):
        return _LimitedCursor(self[:count])


class _EntityLookupCollection:
    def __init__(self, document):
        self.document = document
        self.entity_queries = []

    def find(self, query):
        if "entities.name" in query:
            self.entity_queries.append(query)
            return _LimitedCursor([self.document])
        return _LimitedCursor([])


def test_candidate_discovery_matches_shared_entity_even_when_edge_direction_differs():
    existing = make_semantic_memory(
        "python-favorite-existing",
        "Python is my favorite programming language.",
        "User",
        "FAVORITE_LANGUAGE",
        "Python",
    )
    incoming = make_semantic_memory(
        "python-favorite-incoming",
        "Python is the programming language I like most.",
        "Python",
        "LIKED_BY",
        "User",
    )
    document = existing.model_dump(mode="python")
    collection = _EntityLookupCollection(document)
    engine = object.__new__(DeduplicationEngine)
    engine.memories = collection
    engine.candidate_limit = 8
    engine.pinecone = None
    engine.embedding_function = None
    engine.neo4j = None

    candidates, errors = engine._find_candidates(incoming)

    assert not errors, errors
    assert collection.entity_queries
    assert any(
        candidate.memory.memory_id == "python-favorite-existing"
        and candidate.source == "entity"
        for candidate in candidates
    )


def test_inverse_edge_paraphrase_is_escalated_for_semantic_decision():
    existing = make_semantic_memory(
        "favorite-language-existing",
        "Python is the user's favorite programming language.",
        "User",
        "FAVORITE_LANGUAGE",
        "Python",
    )
    incoming = make_semantic_memory(
        "favorite-language-incoming",
        "Python is the programming language the user likes most.",
        "Python",
        "LIKED_BY",
        "User",
    )
    existing = existing.model_copy(update={"metadata": {}})
    incoming = incoming.model_copy(update={"metadata": {}})
    candidate = MemoryCandidate(
        _record(existing.model_dump(mode="python")),
        "entity",
        0.68,
    )
    engine = object.__new__(DeduplicationEngine)

    evaluation = engine._evaluate(incoming, [candidate])
    decision = engine._decide(incoming, evaluation)

    assert len(evaluation.records) == 1
    assert evaluation.records[0].memory_type_match
    assert evaluation.records[0].semantic >= 0.65
    assert evaluation.records[0].structural == 1.0
    assert decision.operation == "review", repr(decision)
    assert decision.target_memory_id == "favorite-language-existing"


def test_distinct_semantic_relationships_are_saved_as_separate_facts():
    existing = make_semantic_memory(
        "python-language",
        "Python is a programming language.",
        "Python",
        "IS_A",
        "programming language",
    )
    incoming = make_semantic_memory(
        "python-software-use",
        "Python is widely used for software development.",
        "software development",
        "USES",
        "Python",
    )
    engine = object.__new__(DeduplicationEngine)
    candidate = MemoryCandidate(
        _record(existing.model_dump(mode="python")),
        "semantic-regression-test",
    )

    decision = engine._decide(
        incoming,
        engine._evaluate(incoming, [candidate]),
    )

    assert decision.operation == "new", repr(decision)


def test_same_age_is_duplicate():
    old = make_age_memory("age-19-old", 19)
    new = make_age_memory("age-19-new", 19)
    decision = decide_age(new, old)
    assert decision.operation in {"duplicate", "no_op"}, repr(decision)


def test_missing_age_relationship_is_recovered_by_integrity_engine():
    result = MemoryIntegrityEngine().process(
        {
            "memory_type": "personal",
            "content": "The user is 19 years old.",
            "entities": [],
            "relationships": [],
            "metadata": {},
        },
        speaker="user",
        evidence="My age is 19.",
    )
    assert not result.has_blocking_issues
    assert {
        "subject": "User",
        "predicate": "HAS_AGE",
        "object": "19",
    } in result.memory["relationships"]


def test_wrong_extracted_age_relationship_is_corrected():
    result = MemoryIntegrityEngine().process(
        {
            "memory_type": "personal",
            "content": "The user is 19 years old.",
            "relationships": [{
                "subject": "User",
                "predicate": "HAS_AGE",
                "object": "18",
            }],
            "entities": [
                {"name": "User", "type": "Person"},
                {"name": "18", "type": "Age"},
            ],
            "metadata": {},
        },
        speaker="user",
        evidence="My age is 19.",
    )
    age_relations = [
        relation for relation in result.memory["relationships"]
        if relation["predicate"] == "HAS_AGE"
    ]
    assert len(age_relations) == 1
    assert age_relations[0]["object"] == "19"


def test_assistant_age_is_not_used_as_user_age():
    result = MemoryIntegrityEngine().process(
        {
            "memory_type": "personal",
            "content": "The user is 19 years old.",
            "relationships": [],
            "entities": [],
            "metadata": {},
        },
        speaker="assistant",
        evidence="The user is 19 years old.",
    )
    assert result.memory["relationships"] == []

def test_age_evidence_does_not_leak_into_sibling_employment_memory():
    result = MemoryIntegrityEngine().process(
        {
            "memory_type": "personal",
            "content": "The user works at Google.",
            "entities": [
                {"name": "User", "type": "Person"},
                {"name": "Google", "type": "Organization"},
            ],
            "relationships": [{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Google",
            }],
            "metadata": {},
        },
        speaker="user",
        evidence="My age is 19 and I work at Google.",
    )

    assert not any(
        relation.get("predicate") == "HAS_AGE"
        for relation in result.memory["relationships"]
    )


def test_shared_employment_relation_does_not_make_extra_fact_a_duplicate():
    existing = MemorySchema.model_validate({
        "memory_id": "google-employment",
        "user_id": "relationship-superset-test",
        "memory_type": "personal",
        "content": "The user works at Google.",
        "summary": "User works at Google.",
        "category": "Employment",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Google", "type": "Organization"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "Google",
        }],
        "confidence": 0.99,
        "importance": 0.8,
        "stability": "stable",
        "reusability": "high",
    })
    incoming = MemorySchema.model_validate({
        "memory_id": "google-cpp-usage",
        "user_id": "relationship-superset-test",
        "memory_type": "personal",
        "content": "The user works at Google and uses C++ there.",
        "summary": "User uses C++ at Google.",
        "category": "Employment",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Google", "type": "Organization"},
            {"name": "C++", "type": "ProgrammingLanguage"},
        ],
        "relationships": [
            {"subject": "User", "predicate": "WORKS_AT", "object": "Google"},
            {"subject": "User", "predicate": "USES", "object": "C++"},
        ],
        "confidence": 0.99,
        "importance": 0.8,
        "stability": "stable",
        "reusability": "high",
    })

    decision = decide_age(incoming, existing)
    assert decision.operation == "new", repr(decision)



def make_name_memory(memory_id: str, content: str, relationships: list[dict]) -> MemorySchema:
    entities = [{"name": "User", "type": "Person"}]
    for relation in relationships:
        for name in (relation["subject"], relation["object"]):
            if name != "User" and not any(item["name"] == name for item in entities):
                entities.append({"name": name, "type": "Person"})
    return MemorySchema.model_validate({
        "memory_id": memory_id,
        "user_id": "name-test-user",
        "memory_type": "personal",
        "content": content,
        "summary": content,
        "category": "Personal Information",
        "entities": entities,
        "relationships": relationships,
        "confidence": 0.99,
        "importance": 0.7,
        "stability": "stable",
        "reusability": "high",
    })


def test_same_name_fact_with_alternate_same_endpoint_edge_is_duplicate():
    existing = make_name_memory(
        "name-existing",
        "The user's name is Alex.",
        [{"subject": "User", "predicate": "HAS_NAME", "object": "Alex"}],
    )
    incoming = make_name_memory(
        "name-incoming",
        "The user is Alex.",
        [
            {"subject": "User", "predicate": "HAS_NAME", "object": "Alex"},
            {"subject": "User", "predicate": "IDENTICAL_TO", "object": "Alex"},
        ],
    )
    decision = decide_age(incoming, existing)
    assert decision.operation == "duplicate", repr(decision)


def test_name_correction_does_not_mark_unrelated_preference_candidate():
    incoming = make_name_memory(
        "name-jordan",
        "The user's name is Jordan.",
        [{"subject": "User", "predicate": "HAS_NAME", "object": "Jordan"}],
    )
    existing = make_name_memory(
        "dark-mode",
        "The user prefers dark mode.",
        [{"subject": "User", "predicate": "PREFERS", "object": "Dark Mode"}],
    )
    engine = object.__new__(DeduplicationEngine)
    candidate = MemoryCandidate(
        _record(existing.model_dump(mode="python")),
        "regression-test",
    )
    record = engine._evaluate(incoming, [candidate]).records[0]
    assert not record.correction_scope_matches
    assert not record.explicit_correction



def test_explicit_name_value_statement_is_scoped_to_matching_candidate():
    incoming = make_name_memory(
        "name-jordan",
        "My name is Jordan.",
        [{"subject": "User", "predicate": "HAS_NAME", "object": "Jordan"}],
    )
    existing = make_name_memory(
        "name-alex",
        "The user's name is Alex.",
        [{"subject": "User", "predicate": "HAS_NAME", "object": "Alex"}],
    )
    engine = object.__new__(DeduplicationEngine)
    candidate = MemoryCandidate(
        _record(existing.model_dump(mode="python")),
        "regression-test",
    )
    record = engine._evaluate(incoming, [candidate]).records[0]
    assert record.correction_scope_matches
    assert record.explicit_correction

def test_generic_user_states_fact_key_is_not_a_fact_identity():
    assert _metadata_fact_key({"fact_key": "user states"}) == ""
    assert _metadata_fact_key({"fact_key": "user|states"}) == ""
    assert _metadata_fact_key({"fact_key": "user|has_age"}) == "user has age"


def test_generic_states_edges_do_not_create_false_conflicts():
    def statement(memory_id: str, sentence: str) -> MemorySchema:
        memory = make_semantic_memory(
            memory_id,
            sentence,
            "User",
            "STATES",
            sentence,
        )
        return memory.model_copy(update={
            "category": "Conversation Statement",
            "metadata": {"fact_key": "user states"},
        })

    age = statement("states-age", "I am 24 years old.")
    employer = statement("states-employer", "I work at Google.")
    skill = statement(
        "states-skill",
        "I use Python for backend development.",
    )
    learning = statement("states-learning", "I am learning FastAPI.")

    engine = object.__new__(DeduplicationEngine)
    for incoming, existing in (
        (employer, age),
        (skill, age),
        (learning, employer),
        (learning, skill),
    ):
        evaluation = engine._evaluate(
            incoming,
            [MemoryCandidate(
                _record(existing.model_dump(mode="python")),
                "regression-test",
            )],
        )
        record = evaluation.records[0]
        assert not record.contradiction, record
        assert record.structural == 0.0, record
        decision = engine._decide(
            incoming,
            engine._evaluate(
                incoming,
                [MemoryCandidate(
                    _record(existing.model_dump(mode="python")),
                    "regression-test",
                )],
            ),
        )
        assert decision.operation == "new", repr(decision)



def test_learning_synonym_predicates_share_one_canonical_fact():
    assert normalize_relationship_predicate("IS_STUDYING") == "LEARNING"
    assert normalize_relationship_predicate("currently studying") == "LEARNING"
    assert normalize_relationship_predicate("FINISHED_LEARNING") == "LEARNING_COMPLETED"
    assert _dedup_predicate("STUDYING") == _dedup_predicate("LEARNING")


def test_studying_and_learning_are_the_same_existing_fact():
    existing = make_semantic_memory(
        "studying-fastapi",
        "The user is studying FastAPI.",
        "User",
        "IS_STUDYING",
        "FastAPI",
    )
    incoming = make_semantic_memory(
        "learning-fastapi",
        "The user is currently learning FastAPI.",
        "User",
        "LEARNING",
        "FastAPI",
    )
    engine = object.__new__(DeduplicationEngine)
    evaluation = engine._evaluate(
        incoming,
        [MemoryCandidate(_record(existing.model_dump(mode="python")), "entity")],
    )
    assert evaluation.records[0].identity == 1.0
    assert engine._decide(incoming, evaluation).operation == "duplicate"


def test_sorry_phrase_is_an_explicit_correction_for_a_matching_value_slot():
    incoming = make_age_memory("age-26", 26).model_copy(update={
        "content": "The user is 26 years old.",
        "summary": "User's age is 26.",
        "metadata": {"explicit_correction": True},
    })
    existing = make_age_memory("age-25", 25)
    engine = object.__new__(DeduplicationEngine)
    evaluation = engine._evaluate(
        incoming,
        [MemoryCandidate(_record(existing.model_dump(mode="python")), "regression-test")],
    )
    assert _is_explicit_correction("sorry i am 26 year old")
    assert incoming.metadata["explicit_correction"] is True
    assert evaluation.records[0].correction_scope_matches
    assert evaluation.records[0].explicit_correction
    decision = engine._decide(incoming, evaluation)
    assert decision.operation == "supersede"
    assert not decision.jev_escalated


def test_learning_completion_supersedes_in_progress_learning_memory():
    existing = make_semantic_memory(
        "learning-fastapi",
        "The user is learning FastAPI.",
        "User",
        "LEARNING",
        "FastAPI",
    )
    incoming = make_semantic_memory(
        "learning-fastapi-completed",
        "The user has finished learning FastAPI.",
        "User",
        "FINISHED_LEARNING",
        "FastAPI",
    )
    engine = object.__new__(DeduplicationEngine)
    evaluation = engine._evaluate(
        incoming,
        [MemoryCandidate(_record(existing.model_dump(mode="python")), "entity")],
    )
    assert evaluation.records[0].conflict_type == "state_transition"
    assert evaluation.records[0].explicit_correction
    decision = engine._decide(incoming, evaluation)
    assert decision.operation == "supersede"
    assert not decision.jev_escalated


def test_no_longer_employment_is_a_lifecycle_supersession_not_a_denial():
    existing = make_semantic_memory(
        "employment-google",
        "The user works at Google.",
        "User",
        "WORKS_AT",
        "Google",
    )
    incoming = make_semantic_memory(
        "employment-google-ended",
        "The user does not work at Google.",
        "User",
        "NOT_WORKS_AT",
        "Google",
    ).model_copy(update={"summary": "User no longer works at Google."})
    engine = object.__new__(DeduplicationEngine)
    evaluation = engine._evaluate(
        incoming,
        [MemoryCandidate(_record(existing.model_dump(mode="python")), "entity")],
    )
    assert engine._canonical_predicate_for_memory(
        "NOT_WORKS_AT", f"{incoming.content} {incoming.summary}"
    ) == "employment_ended"
    assert evaluation.records[0].conflict_type == "state_transition"
    assert evaluation.records[0].explicit_correction
    decision = engine._decide(incoming, evaluation)
    assert decision.operation == "supersede"
    assert not decision.jev_escalated


def test_relationship_superset_with_strong_paraphrase_is_escalated_not_new():
    existing = make_semantic_memory(
        "python-backend-use",
        "The user uses Python for backend development.",
        "User",
        "USES",
        "Python",
    )
    incoming_payload = make_semantic_memory(
        "python-backend-use-reworded",
        "Python is the language the user uses for backend development.",
        "User",
        "USES",
        "Python",
    ).model_dump(mode="python")
    incoming_payload["relationships"] = [
        {"subject": "User", "predicate": "USES", "object": "Python"},
        {"subject": "Python", "predicate": "USED_FOR", "object": "Backend Development"},
    ]
    incoming_payload["entities"] = [
        {"name": "User", "type": "Person"},
        {"name": "Python", "type": "ProgrammingLanguage"},
        {"name": "Backend Development", "type": "Concept"},
    ]
    incoming = MemorySchema.model_validate(incoming_payload)
    engine = object.__new__(DeduplicationEngine)
    evaluation = engine._evaluate(
        incoming,
        [MemoryCandidate(_record(existing.model_dump(mode="python")), "entity")],
    )
    decision = engine._decide(incoming, evaluation)
    assert decision.operation in {"review", "update", "duplicate"}
    assert decision.operation != "new"
    assert decision.jev_escalated
