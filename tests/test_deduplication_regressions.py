
from instant_memory.deduplication_engine import (
    DeduplicationEngine,
    MemoryCandidate,
    _record,
)
from instant_memory.schema import MemorySchema
from instant_memory.save_mem import _ensure_age_relationship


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


def test_different_ages_are_not_duplicates():
    old = make_age_memory("age-18", 18)
    new = make_age_memory("age-19", 19)

    decision = decide_age(new, old)

    assert decision.operation != "duplicate"
    assert decision.operation != "no_op"


def test_same_age_is_duplicate():
    old = make_age_memory("age-19-old", 19)
    new = make_age_memory("age-19-new", 19)

    decision = decide_age(new, old)

    assert decision.operation in {"duplicate", "no_op"}


def test_missing_age_relationship_is_recovered():
    memory = {
        "content": "My age is 19.",
        "relationships": [],
        "entities": [],
    }

    _ensure_age_relationship(memory, "user")

    assert {
        "subject": "User",
        "predicate": "HAS_AGE",
        "object": "19",
    } in memory["relationships"]


def test_wrong_extracted_age_relationship_is_corrected():
    memory = {
        "content": "My age is 19.",
        "relationships": [{
            "subject": "User",
            "predicate": "HAS_AGE",
            "object": "18",
        }],
        "entities": [],
    }

    _ensure_age_relationship(memory, "user")

    age_relations = [
        relation
        for relation in memory["relationships"]
        if relation["predicate"] == "HAS_AGE"
    ]

    assert len(age_relations) == 1
    assert age_relations[0]["object"] == "19"


def test_assistant_age_is_not_used_as_user_age():
    memory = {
        "content": "The user is 19 years old.",
        "relationships": [],
        "entities": [],
    }

    _ensure_age_relationship(memory, "assistant")

    assert memory["relationships"] == []
