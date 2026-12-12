import importlib

save_mem_module = importlib.import_module("instant_memory.save_mem")


def _event(event_id, *, include_confidence=True):
    memory = {
        "memory_type": "episodic",
        "content": "The user attended a project review in Seattle on March 14, 2025.",
        "summary": "The user attended a project review.",
        "category": "Event",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Seattle", "type": "Location"},
        ],
        "relationships": [],
        "timespan": {"start": "2025-03-14", "end": "2025-03-14"},
        "episodic_details": {
            "event_id": event_id,
            "participants": ["User"],
            "location": "Seattle",
            "actions": [{"order": 1, "action": "Attended the project review"}],
        },
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
    }
    if include_confidence:
        memory["confidence"] = 0.9
    return memory


def test_invalid_member_withholds_its_connected_event_group(monkeypatch):
    monkeypatch.setattr(
        "instant_memory.save_mem._start_background_sync",
        lambda: None,
    )
    saved = []
    monkeypatch.setattr(
        "instant_memory.save_mem.save_memory_to_engine",
        lambda document: saved.append(document) or {"status": "processed"},
    )

    outcomes = save_mem_module._save_extracted_memories(
        "batch-dependency-user",
        "The user attended a project review in Seattle on March 14, 2025.",
        [
            _event("same-event"),
            _event("same-event", include_confidence=False),
        ],
        "user",
        quiet=True,
    )

    assert saved == []
    assert len(outcomes) == 2
    assert all(outcome["status"] == "failed" for outcome in outcomes)
    assert any(
        "dependent group was withheld" in outcome["error"]
        for outcome in outcomes
    )
