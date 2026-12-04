import pytest

from instant_memory.factories.graph_factory import GraphFactory


def _memory():
    return {
        "memory_id": "memory-1",
        "user_id": "graph-user",
        "memory_type": "personal",
        "category": "Employment",
        "confidence": 0.9,
        "importance": 0.7,
        "timespan": {"start": "2020", "end": "2024"},
        "validity": {
            "valid_from": "2020-01-01",
            "valid_until": None,
            "is_current": True,
        },
        "entities": [
            {"name": "I", "type": "Person"},
            {"name": "Acme", "type": "Organization"},
        ],
        "relationships": [
            {
                "subject": "me",
                "predicate": "works_at",
                "object": "Acme",
                "confidence": 0.95,
            },
        ],
    }


def test_graph_factory_creates_user_scoped_nodes_and_typed_relationships():
    result = GraphFactory.create(_memory())

    assert result["memory"] == {
        "memory_id": "memory-1",
        "user_id": "graph-user",
        "memory_type": "personal",
        "category": "Employment",
        "confidence": 0.9,
        "importance": 0.7,
        "timespan_start": "2020",
        "timespan_end": "2024",
        "valid_from": "2020-01-01",
        "valid_until": None,
        "is_current": True,
    }
    assert len(result["entities"]) == 2
    user = next(entity for entity in result["entities"] if entity["name"] == "User")
    employer = next(entity for entity in result["entities"] if entity["name"] == "Acme")
    assert user["user_id"] == employer["user_id"] == "graph-user"

    relationship = result["relationships"][0]
    assert relationship == {
        "user_id": "graph-user",
        "memory_id": "memory-1",
        "subject_id": user["entity_id"],
        "predicate": "WORKS_AT",
        "object_id": employer["entity_id"],
        "timespan_start": "2020",
        "timespan_end": "2024",
        "valid_from": "2020-01-01",
        "valid_until": None,
        "is_current": True,
        "confidence": 0.95,
    }


def test_graph_factory_creates_missing_user_entity_for_relationship():
    memory = _memory()
    memory["entities"] = [{"name": "Acme", "type": "Organization"}]

    result = GraphFactory.create(memory)

    assert len(result["entities"]) == 2
    assert any(entity["name"] == "User" for entity in result["entities"])


def test_graph_factory_rejects_conflicting_entity_types():
    memory = _memory()
    memory["entities"].append({"name": "Acme", "type": "Location"})

    with pytest.raises(ValueError, match="Conflicting entity types"):
        GraphFactory.create(memory)


def test_graph_factory_rejects_relationships_with_unlisted_entities():
    memory = _memory()
    memory["relationships"][0]["object"] = "Unlisted"

    with pytest.raises(ValueError, match="Relationship entities not found"):
        GraphFactory.create(memory)


def test_graph_factory_converts_many_memories_in_order():
    first = _memory()
    second = {**_memory(), "memory_id": "memory-2"}

    documents = GraphFactory.to_documents([first, second])

    assert [document["memory"]["memory_id"] for document in documents] == [
        "memory-1",
        "memory-2",
    ]
