from copy import deepcopy

from instant_memory.identity_resolution import assign_typed_identity


def _event(
    content,
    *,
    start="2025-03-14",
    location="Seattle",
    participants=None,
    event_name="project review",
):
    return {
        "memory_type": "episodic",
        "content": content,
        "summary": content,
        "category": "Event",
        "timespan": {"start": start, "end": start},
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": location, "type": "Location"},
        ],
        "episodic_details": {
            "event_id": None,
            "participants": participants if participants is not None else ["User"],
            "location": location,
            "actions": [{"order": 1, "action": "Participated"}],
        },
        "metadata": (
            {"event_name": event_name} if event_name else {}
        ),
    }


def test_follow_up_statements_for_same_event_get_same_application_id():
    first = _event(
        "The user attended a project review in Seattle on March 14, 2025."
    )
    follow_up = _event(
        "At that project review in Seattle on March 14, 2025, the user agreed to revise the budget."
    )

    assign_typed_identity(first, user_id="identity-user")
    assign_typed_identity(follow_up, user_id="identity-user")

    assert first["episodic_details"]["event_id"]
    assert first["episodic_details"]["event_id"] == follow_up["episodic_details"]["event_id"]
    assert first["episodic_details"]["event_id"].startswith("evt_")


def test_distinct_event_dates_get_distinct_ids():
    first = _event("The user attended a project review.", start="2025-03-14")
    second = _event("The user attended a project review.", start="2025-03-15")

    assign_typed_identity(first, user_id="identity-user")
    assign_typed_identity(second, user_id="identity-user")

    assert first["episodic_details"]["event_id"] != second["episodic_details"]["event_id"]


def test_event_without_strong_anchors_is_not_guessed():
    memory = _event(
        "The user attended an event.",
        start=None,
        location="",
        event_name=None,
    )
    memory["timespan"] = {"start": None, "end": None}
    memory["episodic_details"]["location"] = None
    memory["episodic_details"]["participants"] = []

    assign_typed_identity(memory, user_id="identity-user")

    assert memory["episodic_details"]["event_id"] is None
    assert memory["metadata"]["identity_resolution"]["status"] == "insufficient_anchors"


def test_procedure_id_is_deterministic_and_separate_from_memory_id():
    first = {
        "memory_type": "procedural",
        "procedural_details": {
            "procedure_id": None,
            "name": "Release the service",
            "purpose": "Deploy a service release",
        },
        "metadata": {},
    }
    second = deepcopy(first)

    assign_typed_identity(first, user_id="identity-user")
    assign_typed_identity(second, user_id="identity-user")

    assert first["procedural_details"]["procedure_id"] == second["procedural_details"]["procedure_id"]
    assert first["procedural_details"]["procedure_id"].startswith("proc_")
