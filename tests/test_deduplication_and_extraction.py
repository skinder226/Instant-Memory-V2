import json
from types import SimpleNamespace
import importlib

import pytest

from instant_memory.deduplication_engine import (
    DeduplicationEngine,
    MemoryCandidate,
    _record,
    normalize_relationship_predicate,
)
from instant_memory.save_mem import (
    deduplicate_extracted_memories,
    extract_memories,
    save_memory,
    _is_relevant_review_correction,
    _prompt_due_reviews,
)
from instant_memory.schema import MemorySchema

save_mem_module = importlib.import_module("instant_memory.save_mem")


def memory(
    memory_id: str,
    content: str,
    *,
    category: str = "Employment",
    subject: str = "User",
    predicate: str = "WORKS_AT",
    object_name: str = "Microsoft",
    relationships: bool = True,
    validity: dict | None = None,
) -> MemorySchema:
    data = {
        "memory_id": memory_id,
        "user_id": "test-user",
        "memory_type": "personal",
        "content": content,
        "summary": content,
        "category": category,
        "entities": [
            {"name": subject, "type": "Person"},
            {"name": object_name, "type": "Organization"},
        ],
        "relationships": (
            [{"subject": subject, "predicate": predicate, "object": object_name}]
            if relationships else []
        ),
        "confidence": 0.9,
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
    }
    if validity is not None:
        data["validity"] = validity
    return MemorySchema.model_validate(data)


def decide(incoming: MemorySchema, existing: MemorySchema):
    engine = object.__new__(DeduplicationEngine)
    candidate = MemoryCandidate(_record(existing.model_dump(mode="python")), "unit-test")
    evidence = engine._evaluate(incoming, [candidate])
    return engine._decide(incoming, evidence), evidence


def extracted(content: str, *, category: str = "Personal"):
    return {
        "memory_type": "personal",
        "content": content,
        "summary": content,
        "category": category,
        "relationships": [],
    }


def test_extraction_parses_json_array(monkeypatch, caplog):
    caplog.set_level("INFO")
    payload = [extracted("The user likes Python.")]
    system_prompts = []

    class FakeExtractor:
        @staticmethod
        def invoke(messages):
            system_prompts.append(messages[0]["content"])
            return SimpleNamespace(content=json.dumps(payload))

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    result = extract_memories("I like Python.")

    assert len(result) == 1
    assert result[0]["content"] == "The user likes Python."
    assert "the type from meaning and context" in system_prompts[0].casefold()
    assert "The input was supplied by the user" in system_prompts[0]
    assert "RAW NVIDIA NIM EXTRACTION RESPONSE" in caplog.text
    assert "RAW NVIDIA NIM EXTRACTED MEMORIES" in caplog.text
    assert '"The user likes Python."' in caplog.text


def test_extraction_unwraps_json_object_memories_envelope(monkeypatch):
    payload = {"memories": [extracted("The user prefers dark mode.")]}

    class FakeExtractor:
        @staticmethod
        def invoke(_messages):
            return SimpleNamespace(content=json.dumps(payload))

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    result = extract_memories("I prefer dark mode.")

    assert len(result) == 1
    assert result[0]["content"] == "The user prefers dark mode."


def test_extraction_accepts_single_memory_object_from_json_mode(monkeypatch):
    payload = extracted("The user prefers dark mode.")

    class FakeExtractor:
        @staticmethod
        def invoke(_messages):
            return SimpleNamespace(content=json.dumps(payload))

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    result = extract_memories("I prefer dark mode.")

    assert len(result) == 1
    assert result[0]["content"] == "The user prefers dark mode."


def test_extraction_uses_agent_speaker_context_without_type_argument(monkeypatch):
    payload = [extracted("The assistant deployed the service.")]
    system_prompts = []

    class FakeExtractor:
        @staticmethod
        def invoke(messages):
            system_prompts.append(messages[0]["content"])
            return SimpleNamespace(content=json.dumps(payload))

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    result = extract_memories(
        "I deployed the service.",
        speaker="assistant",
    )

    assert result == payload
    assert "First-person references refer to the assistant/agent" in (
        system_prompts[0]
    )


def test_extraction_rejects_unsupported_speaker():
    with pytest.raises(ValueError, match="speaker"):
        extract_memories("A normal sentence.", speaker="agent")


def test_extraction_accepts_json_code_fence(monkeypatch):
    class FakeExtractor:
        @staticmethod
        def invoke(_messages):
            return SimpleNamespace(
                content='```json\n[{"content":"Likes Python"}]\n```'
            )

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    assert extract_memories("I like Python.")[0]["content"] == "Likes Python"


def test_extraction_rejects_invalid_json(monkeypatch):
    class FakeExtractor:
        @staticmethod
        def invoke(_messages):
            return SimpleNamespace(content="not json")

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    with pytest.raises(json.JSONDecodeError):
        extract_memories("I like Python.")


def test_extraction_keeps_first_person_usage_and_purpose_in_one_memory(monkeypatch):
    personal = {
        **extracted(
            "The user uses Python for backend development.",
            category="Tool Usage",
        ),
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Python", "type": "Technology"},
            {"name": "backend development", "type": "Concept"},
        ],
        "relationships": [
            {"subject": "User", "predicate": "USES", "object": "Python"},
            {
                "subject": "User",
                "predicate": "USES_FOR",
                "object": "backend development",
            },
        ],
        "metadata": {},
    }

    class FakeExtractor:
        @staticmethod
        def invoke(_messages):
            return SimpleNamespace(content=json.dumps([personal]))

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    result = extract_memories("I use Python for backend development.")

    assert len(result) == 1
    saved = result[0]
    assert saved["memory_type"] == "personal"
    assert saved["content"] == "The user uses Python for backend development."
    assert saved["relationships"] == [
        {"subject": "User", "predicate": "USES", "object": "Python"},
        {
            "subject": "User",
            "predicate": "USES_FOR",
            "object": "backend development",
        },
    ]
    assert saved.get("semantic_details") is None


def test_extraction_preserves_usage_role_without_generalizing_the_resource(monkeypatch):
    personal = {
        **extracted(
            "The user uses MongoDB as their primary database.",
            category="Tool Usage",
        ),
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "MongoDB", "type": "Database"},
            {"name": "primary database", "type": "Concept"},
        ],
        "relationships": [
            {"subject": "User", "predicate": "USES", "object": "MongoDB"},
            {
                "subject": "User",
                "predicate": "USES_AS",
                "object": "primary database",
            },
        ],
        "metadata": {},
    }

    class FakeExtractor:
        @staticmethod
        def invoke(_messages):
            return SimpleNamespace(content=json.dumps([personal]))

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    result = extract_memories("I use MongoDB as my primary database.")

    assert len(result) == 1
    assert result[0]["memory_type"] == "personal"
    assert result[0]["content"] == (
        "The user uses MongoDB as their primary database."
    )
    assert {
        "subject": "User",
        "predicate": "USES_AS",
        "object": "primary database",
    } in result[0]["relationships"]


@pytest.mark.parametrize(
    ("resource", "purpose"),
    [
        ("Docker", "containerization"),
        ("React", "frontend development"),
        ("MongoDB", "data storage"),
    ],
)
def test_extraction_usage_qualifier_normalization_is_resource_agnostic(
    monkeypatch,
    resource,
    purpose,
):
    personal = {
        **extracted(
            f"The user uses {resource} for {purpose}.",
            category="Tool Usage",
        ),
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": resource, "type": "Technology"},
            {"name": purpose, "type": "Concept"},
        ],
        "relationships": [
            {"subject": "User", "predicate": "USES", "object": resource},
            {"subject": "User", "predicate": "USES_FOR", "object": purpose},
        ],
        "metadata": {},
    }

    class FakeExtractor:
        @staticmethod
        def invoke(_messages):
            return SimpleNamespace(content=json.dumps([personal]))

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    result = extract_memories(f"I use {resource} for {purpose}.")

    assert len(result) == 1
    assert result[0]["content"] == (
        f"The user uses {resource} for {purpose}."
    )
    assert {
        "subject": "User",
        "predicate": "USES_FOR",
        "object": purpose,
    } in result[0]["relationships"]


def test_extraction_rejects_non_array_json(monkeypatch):
    class FakeExtractor:
        @staticmethod
        def invoke(_messages):
            return SimpleNamespace(content='{"content":"not an array"}')

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    with pytest.raises(ValueError, match="JSON array"):
        extract_memories("I like Python.")


def test_extraction_preserves_invalid_items_for_independent_validation(monkeypatch):
    payload = [None, {"content": "The user lives in Portland."}]

    class FakeExtractor:
        @staticmethod
        def invoke(_messages):
            return SimpleNamespace(content=json.dumps(payload))

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    assert extract_memories("I live in Portland.") == payload


def test_package_console_entry_point_starts_terminal(monkeypatch):
    import instant_memory

    started = []
    monkeypatch.setattr(
        "instant_memory.save_mem.run_terminal",
        lambda: started.append(True),
    )

    instant_memory.main()
    main_module = importlib.import_module("instant_memory.main")
    main_module.main()

    assert started == [True, True]


def test_save_memory_uses_only_caller_supplied_source_reliability(monkeypatch):
    extracted_document = {
        **extracted("The user works at Contoso.", category="Employment"),
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Contoso", "type": "Organization"},
        ],
        "relationships": [
            {"subject": "User", "predicate": "WORKS_AT", "object": "Contoso"}
        ],
        "confidence": 0.9,
        "importance": 0.8,
        "stability": "changing",
        "reusability": "high",
        "source": {
            "speaker": "user",
            "timestamp": None,
            "source_type": "conversation",
            "reliability": 0.99,
        },
    }
    monkeypatch.setattr(
        "instant_memory.save_mem._start_background_sync",
        lambda: None,
    )
    monkeypatch.setattr(
        "instant_memory.save_mem.extract_memories",
        lambda _input, *, speaker: [extracted_document],
    )
    captured = []
    monkeypatch.setattr(
        "instant_memory.save_mem.save_memory_to_engine",
        lambda document: captured.append(document) or {"status": "processed"},
    )

    save_memory(
        "reliability-test",
        "The user works at Contoso.",
        source_reliability=0.72,
    )

    assert captured[0]["source"]["reliability"] == 0.72

    captured.clear()
    save_memory("reliability-test", "The user works at Contoso.")
    assert captured[0]["source"]["reliability"] is None


@pytest.mark.parametrize(
    "invalid_score",
    [-0.01, 1.01, float("nan"), True, 10**1000, "0.9"],
)
def test_save_memory_rejects_invalid_source_reliability(monkeypatch, invalid_score):
    monkeypatch.setattr(
        "instant_memory.save_mem._start_background_sync",
        lambda: None,
    )
    with pytest.raises(ValueError, match="source_reliability"):
        save_memory(
            "reliability-test",
            "The user works at Contoso.",
            source_reliability=invalid_score,
        )


def test_in_message_dedup_removes_exact_normalized_duplicates():
    docs = [
        extracted("The user's name is Skinder."),
        extracted("The user’s name is skinder."),
        extracted("Skinder works at Microsoft.", category="Employment"),
    ]

    result = deduplicate_extracted_memories(docs)

    assert len(result) == 2
    assert result[0]["content"] == "The user's name is Skinder."


def test_in_message_dedup_keeps_different_facts():
    docs = [
        extracted("The user works at Microsoft.", category="Employment"),
        extracted("The user lives in Toronto.", category="Location"),
    ]

    assert len(deduplicate_extracted_memories(docs)) == 2


def test_in_message_dedup_preserves_invalid_items_for_batch_reporting():
    docs = [None, {}, extracted("   ")]

    assert deduplicate_extracted_memories(docs) == docs


def test_in_message_dedup_preserves_distinct_periods_and_relationship_objects():
    first_period = extracted(
        "The user worked at Contoso.",
        category="Employment",
    )
    first_period["timespan"] = {"start": "2019", "end": "2021"}
    second_period = {
        **first_period,
        "timespan": {"start": "2022", "end": "2025"},
    }
    microsoft = extracted(
        "The user works at Microsoft.",
        category="Employment",
    )
    microsoft["relationships"] = [{
        "subject": "User",
        "predicate": "WORKS_AT",
        "object": "Microsoft",
    }]
    google = {
        **microsoft,
        "content": "The user works at Google.",
        "summary": "The user works at Google.",
        "relationships": [{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "Google",
        }],
    }

    assert deduplicate_extracted_memories(
        [first_period, second_period, microsoft, google]
    ) == [first_period, second_period, microsoft, google]


def test_in_message_dedup_preserves_polarity_history_and_numeric_changes():
    affirmative = extracted("I like Python.", category="Preference")
    negative = extracted("I don't like Python.", category="Preference")
    current_residence = extracted("I live in Lahore.", category="Residence")
    former_residence = extracted(
        "I previously lived in Lahore.",
        category="Residence",
    )
    age_18 = extracted("My age is 18.", category="Personal")
    age_19 = extracted("My age is 19.", category="Personal")

    assert deduplicate_extracted_memories(
        [
            affirmative,
            negative,
            current_residence,
            former_residence,
            age_18,
            age_19,
        ]
    ) == [
        affirmative,
        negative,
        current_residence,
        former_residence,
        age_18,
        age_19,
    ]


def test_in_message_dedup_preserves_entity_type_and_validity_changes():
    person = {
        **extracted("The user is associated with Acme.", category="Personal"),
        "entities": [{"name": "Acme", "type": "Organization"}],
        "validity": {"is_current": True},
    }
    place = {
        **person,
        "entities": [{"name": "Acme", "type": "Location"}],
    }
    historical = {
        **person,
        "validity": {"is_current": False},
    }

    assert deduplicate_extracted_memories([person, place, historical]) == [
        person,
        place,
        historical,
    ]


def test_extracted_batch_saves_valid_items_and_returns_invalid_items(monkeypatch):
    from instant_memory.save_mem import _save_extracted_memories

    valid = memory(
        "unused",
        "The user lives in Portland.",
        category="Residence",
        predicate="LIVES_IN",
        object_name="Portland",
    ).model_dump(mode="python")
    for generated_field in ("memory_id", "user_id", "validity", "source"):
        valid.pop(generated_field, None)
    extracted_batch = [None, {"content": ""}, valid]
    saved = []

    monkeypatch.setattr(
        "instant_memory.save_mem._start_background_sync",
        lambda: None,
    )

    def save_to_engine(document):
        saved.append(document)
        return {
            "status": "processed",
            "result": {"memory_id": document["memory_id"], "action": "new"},
        }

    monkeypatch.setattr(
        "instant_memory.save_mem.save_memory_to_engine",
        save_to_engine,
    )

    outcomes = _save_extracted_memories(
        "test-user",
        "I live in Portland.",
        extracted_batch,
        "user",
        quiet=True,
    )

    assert [outcome["status"] for outcome in outcomes] == [
        "failed",
        "failed",
        "processed",
    ]
    assert outcomes[0]["memory"] is None
    assert "content must not be empty" in outcomes[1]["error"]
    assert len(saved) == 1
    assert saved[0]["source"]["speaker"] == "user"


def test_extracted_batch_continues_and_preserves_retry_id_after_save_failure(
    monkeypatch,
):
    from instant_memory.save_mem import _save_extracted_memories

    def extracted_memory(memory_id, content, object_name):
        data = memory(
            memory_id,
            content,
            category="Preference",
            predicate="LIKES",
            object_name=object_name,
        ).model_dump(mode="python")
        for generated_field in ("memory_id", "user_id", "validity", "source"):
            data.pop(generated_field, None)
        return data

    batch = [
        extracted_memory("unused-1", "The user likes hiking.", "hiking"),
        extracted_memory("unused-2", "The user likes cycling.", "cycling"),
    ]
    attempted = []

    monkeypatch.setattr(
        "instant_memory.save_mem._start_background_sync",
        lambda: None,
    )

    def save_to_engine(document):
        attempted.append(document)
        if len(attempted) == 1:
            raise RuntimeError("temporary storage failure")
        return {
            "status": "processed",
            "result": {"memory_id": document["memory_id"], "action": "new"},
        }

    monkeypatch.setattr(
        "instant_memory.save_mem.save_memory_to_engine",
        save_to_engine,
    )

    outcomes = _save_extracted_memories(
        "test-user",
        "I like hiking and cycling.",
        batch,
        "user",
        quiet=True,
    )

    assert [outcome["status"] for outcome in outcomes] == [
        "failed",
        "processed",
    ]
    assert outcomes[0]["memory"]["memory_id"] == attempted[0]["memory_id"]
    assert outcomes[0]["memory"]["user_id"] == "test-user"
    assert attempted[1]["content"] == "The user likes cycling."


def test_factory_defaults_missing_source_before_speaker_assignment():
    from instant_memory.factories.memory_factory import MemoryFactory

    source_less = memory(
        "unused",
        "The user lives in Portland.",
    ).model_dump(mode="python")
    source_less.pop("source")

    document = MemoryFactory.to_documents(
        [source_less],
        "factory-user",
        "assistant",
    )[0]

    assert document["source"]["speaker"] == "assistant"


def test_review_correction_must_match_the_disputed_relationship():
    review = {
        "memory": {
            "category": "Employment History",
            "relationships": [{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Google",
            }],
        },
        "existing_memory": {
            "category": "Employment History",
            "relationships": [{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Microsoft",
            }],
        },
    }
    valid = extracted("The user works at Amazon.", category="Employment")
    valid["relationships"] = [{
        "subject": "User",
        "predicate": "WORKS_AT",
        "object": "Amazon",
    }]
    unrelated = extracted("The user lives in New York.", category="Residence")
    unrelated["relationships"] = [{
        "subject": "User",
        "predicate": "LIVES_IN",
        "object": "New York",
    }]

    assert _is_relevant_review_correction([valid], review) == [valid]
    assert _is_relevant_review_correction([unrelated], review) == []


def test_review_prompt_shows_only_two_facts_and_option_one_selects_newer(
    monkeypatch,
    capsys,
):
    review = {
        "review_id": "private-review-id",
        "target_memory_id": "private-memory-id",
        "memory": {"content": "The user works at Google."},
        "existing_memory": {"content": "The user works at Microsoft."},
    }
    pending = iter((review, None))
    actions = []

    def get_next_review(user_id):
        assert user_id == "terminal-user"
        return next(pending)

    def mark_prompted(user_id, review_id):
        assert (user_id, review_id) == (
            "terminal-user",
            "private-review-id",
        )

    def read_choice(prompt):
        assert prompt == "Choice [1/2/3/S]: "
        return "1"

    def resolve(*args, **kwargs):
        actions.append((args, kwargs))

    monkeypatch.setattr(
        save_mem_module,
        "next_due_review",
        get_next_review,
    )
    monkeypatch.setattr(
        save_mem_module,
        "mark_review_prompted",
        mark_prompted,
    )
    monkeypatch.setattr(
        save_mem_module,
        "_timed_input",
        read_choice,
    )
    monkeypatch.setattr(
        save_mem_module,
        "resolve_review",
        resolve,
    )

    _prompt_due_reviews("terminal-user")

    output = capsys.readouterr().out
    flattened_output = " ".join(output.split())
    assert "You previously said: The user works at Microsoft." in flattened_output
    assert "Now you said: The user works at Google." in flattened_output
    assert "1. The user works at Google." in output
    assert "2. The user works at Microsoft." in output
    assert "3. Other (enter the correct fact)" in output
    assert "private-review-id" not in output
    assert "private-memory-id" not in output
    assert actions[0][1]["action"] == "accept_newer"


def test_review_choice_timeout_keeps_review_pending(monkeypatch, capsys):
    review = {
        "review_id": "expired-review",
        "memory": {"content": "The user works at Google."},
        "existing_memory": {"content": "The user works at Microsoft."},
    }
    calls = []

    def get_next_review(user_id):
        assert user_id == "terminal-user"
        return review if not calls else None

    def expire_review(user_id, review_id):
        calls.append((user_id, review_id))

    monkeypatch.setattr(save_mem_module, "next_due_review", get_next_review)
    monkeypatch.setattr(
        save_mem_module,
        "mark_review_prompted",
        lambda user_id, review_id: (user_id, review_id),
    )
    monkeypatch.setattr(
        save_mem_module,
        "_timed_input",
        lambda prompt: None if prompt.startswith("Choice") else "",
    )
    monkeypatch.setattr(
        save_mem_module,
        "expire_pending_review",
        expire_review,
    )

    _prompt_due_reviews("terminal-user")

    output = capsys.readouterr().out
    assert calls == [("terminal-user", "expired-review")]
    assert "That choice expired. The question is still pending." in output


def test_unrelated_other_answer_is_silently_deferred_without_saving(
    monkeypatch,
    capsys,
):
    review = {
        "review_id": "private-review-id",
        "target_memory_id": "private-memory-id",
        "memory": {
            "content": "The user works at Google.",
            "relationships": [{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Google",
            }],
        },
        "existing_memory": {
            "content": "The user works at Microsoft.",
            "relationships": [{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Microsoft",
            }],
        },
    }
    pending = iter((review, None))
    answers = iter(("3", "I live in New York."))
    deferred = []

    def get_next_review(user_id):
        assert user_id == "terminal-user"
        return next(pending)

    def mark_prompted(user_id, review_id):
        assert (user_id, review_id) == (
            "terminal-user",
            "private-review-id",
        )

    def read_answer(prompt):
        assert prompt
        return next(answers)

    def extract_wrong_topic(text):
        assert text.startswith("Correction:")
        return [{
            "category": "Residence",
            "relationships": [{
                "subject": "User",
                "predicate": "LIVES_IN",
                "object": "New York",
            }],
        }]

    def defer_review(user_id, review_id):
        deferred.append((user_id, review_id))

    def fail_if_saved(*args):
        if args:
            pytest.fail("unrelated correction was saved")

    monkeypatch.setattr(
        save_mem_module,
        "next_due_review",
        get_next_review,
    )
    monkeypatch.setattr(
        save_mem_module,
        "mark_review_prompted",
        mark_prompted,
    )
    monkeypatch.setattr(
        save_mem_module,
        "_timed_input",
        read_answer,
    )
    monkeypatch.setattr(
        save_mem_module,
        "extract_memories",
        extract_wrong_topic,
    )
    monkeypatch.setattr(
        save_mem_module,
        "defer_invalid_review_answer",
        defer_review,
    )
    monkeypatch.setattr(
        save_mem_module,
        "_save_extracted_memories",
        fail_if_saved,
    )

    _prompt_due_reviews("terminal-user")

    output = capsys.readouterr().out
    assert deferred == [("terminal-user", "private-review-id")]
    assert "not saved" not in output
    assert "private-review-id" not in output


def test_relevant_other_answer_is_saved_and_closes_the_review(monkeypatch):
    review = {
        "review_id": "review-id",
        "target_memory_id": "earlier-id",
        "memory": {
            "memory_id": "newer-id",
            "content": "The user works at Google.",
            "relationships": [{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Google",
            }],
        },
        "existing_memory": {
            "memory_id": "earlier-id",
            "content": "The user works at Microsoft.",
            "relationships": [{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Microsoft",
            }],
        },
    }
    correction = extracted(
        "The user works at Amazon.",
        category="Employment",
    )
    correction["relationships"] = [{
        "subject": "User",
        "predicate": "WORKS_AT",
        "object": "Amazon",
    }]
    pending = iter((review, None))
    answers = iter(("3", "I work at Amazon."))
    saves = []
    resolutions = []

    def get_next_review(user_id):
        assert user_id == "terminal-user"
        return next(pending)

    def mark_prompted(user_id, review_id):
        assert (user_id, review_id) == ("terminal-user", "review-id")

    def read_answer(prompt):
        assert prompt
        return next(answers)

    def extract_correction(text):
        assert text.startswith("Correction:")
        return [correction]

    def save_extracted(*args, **kwargs):
        saves.append((args, kwargs))
        return [{"result": {"memory_id": "corrected-id"}}]

    def pending_reviews(user_id, **kwargs):
        assert user_id == "terminal-user"
        assert kwargs == {"limit": 500}
        return [review]

    def resolve(*args, **kwargs):
        resolutions.append((args, kwargs))

    monkeypatch.setattr(
        save_mem_module,
        "next_due_review",
        get_next_review,
    )
    monkeypatch.setattr(
        save_mem_module,
        "mark_review_prompted",
        mark_prompted,
    )
    monkeypatch.setattr(
        save_mem_module,
        "_timed_input",
        read_answer,
    )
    monkeypatch.setattr(
        save_mem_module,
        "extract_memories",
        extract_correction,
    )
    monkeypatch.setattr(
        save_mem_module,
        "_save_extracted_memories",
        save_extracted,
    )
    monkeypatch.setattr(
        save_mem_module,
        "list_reviews",
        pending_reviews,
    )
    monkeypatch.setattr(
        save_mem_module,
        "resolve_review",
        resolve,
    )

    _prompt_due_reviews("terminal-user")

    assert len(saves) == 1
    assert saves[0][0][2] == [correction]
    assert saves[0][1]["quiet"] is True
    assert resolutions[0][1]["action"] == "neither_correct"
    assert resolutions[0][1]["corrected_memory_id"] == "corrected-id"


def test_failed_other_correction_does_not_close_review(monkeypatch, capsys):
    review = {
        "review_id": "review-id",
        "target_memory_id": "earlier-id",
        "memory": {
            "content": "The user works at Google.",
            "relationships": [{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Google",
            }],
        },
        "existing_memory": {
            "content": "The user works at Microsoft.",
            "relationships": [{
                "subject": "User",
                "predicate": "WORKS_AT",
                "object": "Microsoft",
            }],
        },
    }
    correction = extracted(
        "The user works at Amazon.",
        category="Employment",
    )
    correction["relationships"] = [{
        "subject": "User",
        "predicate": "WORKS_AT",
        "object": "Amazon",
    }]
    pending = iter((review, None))
    answers = iter(("3", "I work at Amazon."))
    resolutions = []

    monkeypatch.setattr(
        save_mem_module,
        "next_due_review",
        lambda _user_id: next(pending),
    )
    monkeypatch.setattr(
        save_mem_module,
        "mark_review_prompted",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        save_mem_module,
        "_timed_input",
        lambda _prompt: next(answers),
    )
    monkeypatch.setattr(
        save_mem_module,
        "extract_memories",
        lambda _text: [correction],
    )
    monkeypatch.setattr(
        save_mem_module,
        "_save_extracted_memories",
        lambda *_args, **_kwargs: [{
            "status": "failed",
            "error": "database unavailable",
        }],
    )
    monkeypatch.setattr(
        save_mem_module,
        "list_reviews",
        lambda *_args, **_kwargs: [review],
    )
    monkeypatch.setattr(
        save_mem_module,
        "resolve_review",
        lambda *args, **kwargs: resolutions.append((args, kwargs)),
    )

    _prompt_due_reviews("terminal-user")

    output = capsys.readouterr().out
    assert resolutions == []
    assert "review remains pending" in output
    assert "Saved." not in output
    assert "database unavailable" not in output


def test_exact_existing_memory_is_noop():
    existing = memory("old", "The user works at Microsoft.")
    incoming = memory("new", "The user works at Microsoft.")

    decision, _ = decide(incoming, existing)

    assert decision.operation == "duplicate"
    assert decision.target_memory_id == "old"


def test_reworded_team_membership_is_same_employment_fact():
    existing = memory(
        "old", "The user works at Micrsoft.", object_name="Micrsoft"
    )
    incoming = memory(
        "new",
        "The user is a member of the Microsoft team.",
        category="Team Membership",
        predicate="MEMBEROF",
        object_name="Microsoft team",
    )

    decision, _ = decide(incoming, existing)

    assert decision.operation == "duplicate"
    assert decision.target_memory_id == "old"


def test_relationship_predicate_aliases_are_normalized():
    assert normalize_relationship_predicate("MEMBEROF") == "MEMBER_OF"
    assert normalize_relationship_predicate("member of") == "MEMBER_OF"
    assert normalize_relationship_predicate("works at") == "WORKS_AT"
    assert normalize_relationship_predicate("employed by") == "WORKS_AT"


def test_same_predicate_with_different_employer_is_conflict():
    existing = memory(
        "old", "The user works at Microsoft.", object_name="Microsoft"
    )
    incoming = memory(
        "new", "The user works at Google.", object_name="Google"
    )

    decision, evidence = decide(incoming, existing)

    assert evidence.records[0].contradiction is True
    assert evidence.records[0].conflict_type == "potentially_single_valued"
    assert decision.operation == "needs_review"
    assert decision.target_memory_id == "old"


def test_changed_name_is_supersede_not_duplicate_or_generic_conflict():
    existing = memory(
        "old",
        "The user's name is Fasil.",
        category="Personal Information",
        predicate="HAS_NAME",
        object_name="Fasil",
    )
    incoming = memory(
        "new",
        "The user's name is Skinder.",
        category="Personal Information",
        predicate="HAS_NAME",
        object_name="Skinder",
    )

    decision, _ = decide(incoming, existing)

    assert decision.operation == "supersede"
    assert decision.target_memory_id == "old"


def test_historical_name_does_not_conflict_with_new_current_name():
    existing = memory(
        "old",
        "The user's name was Fasil.",
        category="Personal Information",
        predicate="HAS_NAME",
        object_name="Fasil",
        validity={"is_current": False},
    )
    incoming = memory(
        "new",
        "The user's name is Skinder.",
        category="Personal Information",
        predicate="HAS_NAME",
        object_name="Skinder",
    )

    decision, evidence = decide(incoming, existing)

    assert evidence.records[0].contradiction is False
    assert decision.operation == "new"


def test_same_subject_but_different_relationship_is_not_duplicate():
    existing = memory(
        "old",
        "The user works at Microsoft.",
        predicate="WORKS_AT",
        object_name="Microsoft",
    )
    incoming = memory(
        "new",
        "The user uses Microsoft.",
        predicate="USES",
        object_name="Microsoft",
    )

    decision, evidence = decide(incoming, existing)

    assert evidence.records[0].contradiction is False
    assert decision.operation == "new"


def test_same_relationship_to_different_subject_is_not_conflict():
    existing = memory(
        "old",
        "The user works at Microsoft.",
        subject="User",
        predicate="WORKS_AT",
        object_name="Microsoft",
    )
    incoming = memory(
        "new",
        "Alex works at Microsoft.",
        subject="Alex",
        predicate="WORKS_AT",
        object_name="Microsoft",
    )

    decision, evidence = decide(incoming, existing)

    assert evidence.records[0].contradiction is False
    assert decision.operation == "new"


def test_close_enrichment_is_classified_as_update():
    existing = memory(
        "old",
        "The user is software developer.",
        category="Personal",
        relationships=False,
    )
    incoming = memory(
        "new",
        "The user is a software developer.",
        category="Personal",
        relationships=False,
    )

    decision, _ = decide(incoming, existing)

    assert decision.operation == "update"
    assert decision.target_memory_id == "old"


def test_uncertain_similar_fact_is_sent_to_review():
    existing = memory(
        "old",
        "The user is a software developer.",
        category="Personal",
        relationships=False,
    )
    incoming = memory(
        "new",
        "The user is a software developer for web applications.",
        category="Personal",
        relationships=False,
    )

    decision, _ = decide(incoming, existing)

    assert decision.operation == "review"
    assert decision.target_memory_id == "old"

def test_extraction_resolves_there_to_explicit_workplace_context(monkeypatch):
    personal = {
        **extracted("The user uses C++ at Google.", category="Technology Usage"),
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "C++", "type": "ProgrammingLanguage"},
            {"name": "Google", "type": "Organization"},
        ],
        "relationships": [
            {"subject": "User", "predicate": "USES", "object": "C++"},
            {"subject": "User", "predicate": "USES_AT", "object": "Google"},
        ],
        "metadata": {"depends_on": {}},
    }

    class FakeExtractor:
        @staticmethod
        def invoke(_messages):
            return SimpleNamespace(content=json.dumps([personal]))

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    result = extract_memories("I work at Google and I use C++ there.")

    assert len(result) == 1
    assert {
        "subject": "User",
        "predicate": "USES",
        "object": "C++",
    } in result[0]["relationships"]
    assert {
        "subject": "User",
        "predicate": "USES_AT",
        "object": "Google",
    } in result[0]["relationships"]
    assert result[0]["metadata"]["depends_on"] == {}


def test_there_context_is_not_guessed_when_no_explicit_workplace_anchor(monkeypatch):
    personal = {
        **extracted("The user uses C++ there.", category="Technology Usage"),
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "C++", "type": "ProgrammingLanguage"},
        ],
        "relationships": [
            {"subject": "User", "predicate": "USES", "object": "C++"},
        ],
        "metadata": {"depends_on": {}},
    }

    class FakeExtractor:
        @staticmethod
        def invoke(_messages):
            return SimpleNamespace(content=json.dumps([personal]))

    monkeypatch.setattr("instant_memory.save_mem.Extractor", FakeExtractor)

    result = extract_memories("I use C++ there.")

    assert result[0]["relationships"] == personal["relationships"]

def test_graph_candidate_search_includes_dependency_entities_and_direction():
    class Cursor(list):
        def limit(self, _count):
            return self

        def sort(self, *_args):
            return self

    class Memories:
        def find(self, *_args, **_kwargs):
            return Cursor()

    class GraphSession:
        def __init__(self):
            self.params = None
            self.query = None

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def run(self, query, **params):
            self.query = query
            self.params = params
            return []

    class Neo4j:
        def __init__(self):
            self.current_session = GraphSession()

        def session(self):
            return self.current_session

    from instant_memory.schema import EntitySchema

    incoming = memory(
        "incoming",
        "Backend Development depends on Python.",
        category="Technology Dependency",
        relationships=False,
    ).model_copy(update={
        "entities": [
            EntitySchema(name="Backend Development", type="Concept"),
            EntitySchema(name="Python", type="ProgrammingLanguage"),
        ],
        "metadata": {"depends_on": {"Backend Development": "Python"}},
    })
    graph = Neo4j()
    engine = object.__new__(DeduplicationEngine)
    engine.memories = Memories()
    engine.candidate_limit = 10
    engine.pinecone = None
    engine.embedding_function = None
    engine.neo4j = graph

    engine._find_candidates(incoming)

    assert graph.current_session.params["entity_keys"] == [
        "backend development",
        "python",
    ]
    assert graph.current_session.params["subject_keys"] == [
        "backend development",
    ]
    assert graph.current_session.params["predicates"] == ["DEPENDS_ON"]
    assert graph.current_session.query.timeout == 15.0



def test_pinecone_candidate_query_receives_explicit_timeout():
    class Cursor(list):
        def limit(self, _count):
            return self

        def sort(self, *_args):
            return self

    class Memories:
        def find(self, *_args, **_kwargs):
            return Cursor()

    class Pinecone:
        def __init__(self):
            self.query_kwargs = None

        def query(self, **kwargs):
            self.query_kwargs = kwargs
            return {"matches": []}

    engine = object.__new__(DeduplicationEngine)
    pinecone = Pinecone()
    engine.memories = Memories()
    engine.candidate_limit = 5
    engine.pinecone = pinecone
    engine.embedding_function = lambda _text: [0.1, 0.2]
    engine.neo4j = None
    engine.vector_min_score = 0.0

    engine._find_candidates(memory("incoming", "I work at Google."))

    assert pinecone.query_kwargs["timeout"] == 15.0

def test_connected_memories_sharing_context_entity_are_withheld_on_jev_failure(
    monkeypatch,
):
    from instant_memory.save_mem import (
        _save_extracted_memories,
        RelationshipVerificationUnavailable,
    )

    def raw_memory(content, *, predicate, object_name, category):
        data = memory(
            "unused",
            content,
            category=category,
            predicate=predicate,
            object_name=object_name,
        ).model_dump(mode="python")
        for generated_field in ("memory_id", "user_id", "validity", "source"):
            data.pop(generated_field, None)
        return data

    employment = raw_memory(
        "The user works at Google.",
        predicate="WORKS_AT",
        object_name="Google",
        category="Employment",
    )
    usage = raw_memory(
        "The user uses C++ at Google.",
        predicate="USES",
        object_name="C++",
        category="Programming Language Usage",
    )
    usage["entities"].append({"name": "Google", "type": "Organization"})
    usage["relationships"].append({
        "subject": "User",
        "predicate": "USES_AT",
        "object": "Google",
    })

    def validate(candidate, **_kwargs):
        if candidate["content"] == usage["content"]:
            raise RelationshipVerificationUnavailable(
                "JEV timed out while verifying the usage memory."
            )
        return SimpleNamespace(has_blocking_issues=False, memory=candidate)

    saved = []
    monkeypatch.setattr(
        "instant_memory.save_mem._start_background_sync",
        lambda: None,
    )
    monkeypatch.setattr(
        "instant_memory.save_mem._validate_memory_with_corrections",
        validate,
    )
    monkeypatch.setattr(
        "instant_memory.save_mem.save_memory_to_engine",
        lambda document: saved.append(document) or {"status": "processed"},
    )

    outcomes = _save_extracted_memories(
        "test-user",
        "I work at Google and I use C++ there.",
        [employment, usage],
        "user",
        quiet=True,
    )

    assert saved == []
    assert [item["status"] for item in outcomes] == ["failed", "failed"]
    assert "connected memory" in outcomes[0]["error"]
    assert "JEV timed out" in outcomes[1]["error"]


def test_groq_correction_cannot_rewrite_a_jev_supported_relationship(monkeypatch):
    original = {
        "memory_type": "personal",
        "content": "The user uses C++ at Google.",
        "relationships": [
            {"subject": "User", "predicate": "USES", "object": "C++"},
            {"subject": "User", "predicate": "USES_AT", "object": "Google"},
        ],
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "C++", "type": "ProgrammingLanguage"},
            {"name": "Google", "type": "Organization"},
        ],
        "metadata": {},
        "source": {},
    }
    corrected = {
        **original,
        "content": "The user works at Google and likes C++.",
        "relationships": [
            {"subject": "User", "predicate": "WORKS_AT", "object": "Google"},
            {"subject": "User", "predicate": "LIKES", "object": "C++"},
        ],
    }
    blocking_result = SimpleNamespace(
        issues=[{
            "severity": "blocking",
            "code": "relationship_not_supported_by_evidence",
            "path": "relationships[1]",
            "message": "JEV marked USES_AT insufficient.",
        }],
        memory=original,
    )
    monkeypatch.setattr(
        save_mem_module._integrity_engine,
        "process",
        lambda *_args, **_kwargs: blocking_result,
    )
    monkeypatch.setattr(
        save_mem_module,
        "_correct_extracted_memory",
        lambda **_kwargs: corrected,
    )

    with pytest.raises(ValueError, match="changed or removed a relationship that JEV had not rejected"):
        save_mem_module._validate_memory_with_corrections(
            original,
            user_id="correction-regression-user",
            speaker="user",
            original_input="I work at Google and I use C++ there.",
        )
