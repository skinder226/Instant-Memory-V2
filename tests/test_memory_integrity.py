import pytest

from instant_memory.memory_integrity_engine import MemoryIntegrityEngine


def _engine():
    return MemoryIntegrityEngine()


def test_wrong_age_relationship_is_reconciled_to_source_evidence():
    memory = {
        "memory_type": "personal",
        "content": "The user is 19 years old.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "18", "type": "Age"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "HAS_AGE",
            "object": "18",
        }],
        "metadata": {},
    }

    result = _engine().process(
        memory,
        speaker="user",
        evidence="My age is 19.",
    )

    assert not result.has_blocking_issues, result.issues
    assert result.memory["relationships"] == [{
        "subject": "User",
        "predicate": "HAS_AGE",
        "object": "19",
    }]
    assert any(entity["name"] == "19" for entity in result.memory["entities"])
    assert not any(entity["name"] == "18" for entity in result.memory["entities"])


def test_relationship_object_endpoint_is_added_only_when_source_supports_it():
    memory = {
        "memory_type": "personal",
        "content": "The user uses Docker.",
        "entities": [{"name": "User", "type": "Person"}],
        "relationships": [{
            "subject": "User",
            "predicate": "USES",
            "object": "Docker",
        }],
        "metadata": {},
    }

    result = _engine().process(
        memory,
        speaker="user",
        evidence="I use Docker.",
    )

    assert not result.has_blocking_issues, result.issues
    assert {"name": "Docker", "type": "Concept"} in result.memory["entities"]


def test_present_progressive_employment_relationship_is_supported():
    memory = {
        "memory_type": "personal",
        "content": "The user is working at Google.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Google", "type": "Organization"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "Google",
        }],
        "metadata": {"fact_key": "user|works_at"},
    }

    result = _engine().process(
        memory,
        speaker="user",
        evidence="I am working at google",
    )

    assert not result.has_blocking_issues, result.issues


def test_relationship_without_evidence_is_blocking():
    memory = {
        "memory_type": "personal",
        "content": "The user likes Python.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Python", "type": "Technology"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "Python",
        }],
        "metadata": {},
    }

    result = _engine().process(
        memory,
        speaker="user",
        evidence="I like Python.",
    )

    assert result.has_blocking_issues
    assert any(
        issue["code"] == "relationship_not_supported_by_evidence"
        for issue in result.issues
    )


def test_explicit_negation_is_preserved_in_graph_predicate():
    memory = {
        "memory_type": "personal",
        "content": "The user does not use Docker.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Docker", "type": "Technology"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "USES",
            "object": "Docker",
        }],
        "metadata": {"polarity": "positive"},
    }

    result = _engine().process(
        memory,
        speaker="user",
        evidence="I do not use Docker.",
    )

    assert not result.has_blocking_issues, result.issues
    assert result.memory["relationships"][0]["predicate"] == "DOES_NOT_USE"
    assert result.memory["metadata"].get("polarity") in {None, "negative"}


def test_semantic_missing_is_a_relationship_is_repaired_from_evidence():
    memory = {
        "memory_type": "semantic",
        "content": "Python is a programming language.",
        "entities": [
            {"name": "Python", "type": "Technology"},
            {"name": "Programming language", "type": "Concept"},
        ],
        "relationships": [],
        "semantic_details": {
            "assertion_status": "explicit",
            "supporting_evidence": [],
        },
        "metadata": {},
    }

    result = _engine().process(
        memory,
        speaker="user",
        evidence="Python is a programming language.",
    )

    assert not result.has_blocking_issues, result.issues
    assert result.memory["relationships"] == [{
        "subject": "Python",
        "predicate": "IS_A",
        "object": "Programming language",
    }]
    assert result.memory["semantic_details"]["supporting_evidence"] == [
        "Python is a programming language."
    ]


def test_episodic_missing_participation_and_location_edges_are_repaired():
    evidence = (
        "The user attended a project review in Seattle on March 14, 2025."
    )
    memory = {
        "memory_type": "episodic",
        "content": evidence,
        "timespan": {"start": "2025-03-14", "end": "2025-03-14"},
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Seattle", "type": "Location"},
        ],
        "relationships": [],
        "episodic_details": {
            "event_id": None,
            "participants": ["User"],
            "location": "Seattle",
            "actions": [{"order": 1, "action": "Presented the dashboard"}],
        },
        "metadata": {},
    }

    result = _engine().process(
        memory,
        speaker="user",
        evidence=evidence,
    )

    assert not result.has_blocking_issues, result.issues
    assert {
        "subject": "User",
        "predicate": "ATTENDED",
        "object": "project review",
    } in result.memory["relationships"]
    assert {
        "subject": "project review",
        "predicate": "LOCATED_IN",
        "object": "Seattle",
    } in result.memory["relationships"]


def test_unsupported_orphan_entity_is_reported_and_removed():
    memory = {
        "memory_type": "personal",
        "content": "The user likes Python.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Python", "type": "Technology"},
            {"name": "Unmentioned Package", "type": "Package"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "LIKES",
            "object": "Python",
        }],
        "metadata": {},
    }

    result = _engine().process(
        memory,
        speaker="user",
        evidence="I like Python.",
    )

    assert not result.has_blocking_issues, result.issues
    assert not any(
        entity["name"] == "Unmentioned Package"
        for entity in result.memory["entities"]
    )
    assert any(issue["code"] == "orphan_entity" for issue in result.issues)


def test_temporal_memory_without_time_anchor_is_warned_not_silently_clean():
    result = _engine().process(
        {
            "memory_type": "temporal",
            "content": "The project has a deadline.",
            "entities": [],
            "relationships": [],
            "metadata": {},
        },
        speaker="user",
        evidence="The project has a deadline.",
    )

    assert result.status == "valid_with_warnings"
    assert any(issue["code"] == "temporal_anchor_missing" for issue in result.issues)


def test_event_non_attendance_is_not_rewritten_as_positive_attendance():
    evidence = (
        "The user did not attend a project review in Seattle on March 14, 2025."
    )
    result = _engine().process(
        {
            "memory_type": "episodic",
            "content": evidence,
            "timespan": {"start": "2025-03-14", "end": "2025-03-14"},
            "entities": [
                {"name": "User", "type": "Person"},
                {"name": "Seattle", "type": "Location"},
            ],
            "relationships": [],
            "episodic_details": {
                "event_id": "event-nonattendance",
                "participants": ["User"],
                "location": "Seattle",
                "actions": [{"order": 1, "action": "Did not attend"}],
            },
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    assert not result.has_blocking_issues, result.issues
    assert {
        "subject": "User",
        "predicate": "DID_NOT_ATTEND",
        "object": "project review",
    } in result.memory["relationships"]
    assert result.memory["metadata"].get("polarity") is None


def test_missing_negative_tool_relationship_is_recovered_without_positive_edge():
    result = _engine().process(
        {
            "memory_type": "personal",
            "content": "The user does not use Docker.",
            "entities": [],
            "relationships": [],
            "metadata": {},
        },
        speaker="user",
        evidence="I do not use Docker.",
    )

    assert not result.has_blocking_issues, result.issues
    assert result.memory["relationships"] == [{
        "subject": "User",
        "predicate": "DOES_NOT_USE",
        "object": "Docker",
    }]
    assert result.memory["metadata"]["polarity"] == "negative"


def test_negative_semantic_assertion_does_not_create_positive_is_a_edge():
    result = _engine().process(
        {
            "memory_type": "semantic",
            "content": "Python is not a database.",
            "entities": [
                {"name": "Python", "type": "Technology"},
                {"name": "Database", "type": "Concept"},
            ],
            "relationships": [],
            "semantic_details": {
                "assertion_status": "explicit",
                "supporting_evidence": [],
            },
            "metadata": {},
        },
        speaker="user",
        evidence="Python is not a database.",
    )

    assert not result.has_blocking_issues, result.issues
    assert result.memory["relationships"] == [{
        "subject": "Python",
        "predicate": "IS_NOT_A",
        "object": "Database",
    }]
    assert result.memory["metadata"]["polarity"] == "negative"


def test_negation_in_another_clause_does_not_flip_positive_relationship():
    result = _engine().process(
        {
            "memory_type": "personal",
            "content": "The user uses Docker but does not use Kubernetes.",
            "entities": [
                {"name": "User", "type": "Person"},
                {"name": "Docker", "type": "Technology"},
                {"name": "Kubernetes", "type": "Technology"},
            ],
            "relationships": [{
                "subject": "User",
                "predicate": "USES",
                "object": "Docker",
            }],
            "metadata": {"polarity": "positive"},
        },
        speaker="user",
        evidence="I use Docker but do not use Kubernetes.",
    )

    assert not result.has_blocking_issues, (
        result.issues, result.memory["relationships"]
    )
    assert {
        "subject": "User",
        "predicate": "USES",
        "object": "Docker",
    } in result.memory["relationships"]
    assert {
        "subject": "User",
        "predicate": "DOES_NOT_USE",
        "object": "Kubernetes",
    } in result.memory["relationships"]
    assert result.memory["metadata"].get("polarity") is None



def test_semantic_verifier_accepts_spelling_errors_when_source_entails_claim():
    def verifier(evidence, speaker, memory_type, relationships):
        assert memory_type == "semantic"
        assert speaker == "user"
        return [{
            "index": 0, "verdict": "supported",
            "evidence_quote": "Python is programing lanuage",
            "reason": "The source directly asserts the classification despite spelling errors.",
        }]

    result = MemoryIntegrityEngine(relationship_verifier=verifier).process(
        {
            "memory_type": "semantic",
            "content": "Python is a programming language.",
            "entities": [
                {"name": "Python", "type": "ProgrammingLanguage"},
                {"name": "programing lanuage", "type": "Concept"},
            ],
            "relationships": [{
                "subject": "Python", "predicate": "IS_A", "object": "programing lanuage",
            }],
            "semantic_details": {
                "assertion_status": "explicit",
                "supporting_evidence": [],
                "related_memory_ids": [],
            },
            "metadata": {},
        },
        speaker="user",
        evidence="Python is programing lanuage",
    )
    assert not result.has_blocking_issues, result.issues


def test_semantic_verifier_is_used_for_every_memory_type():
    for memory_type in ("personal", "semantic", "episodic", "procedural", "temporal", "task"):
        calls = []

        def verifier(evidence, speaker, received_type, relationships):
            calls.append(received_type)
            return [{
                "index": 0, "verdict": "supported",
                "evidence_quote": "Alice manages Project Atlas.",
                "reason": "The subject, action, and object are explicitly linked.",
            }]

        result = MemoryIntegrityEngine(relationship_verifier=verifier).process(
            {
                "memory_type": memory_type,
                "content": "Alice manages Project Atlas.",
                "entities": [
                    {"name": "Alice", "type": "Person"},
                    {"name": "Project Atlas", "type": "Project"},
                ],
                "relationships": [{
                    "subject": "Alice", "predicate": "MANAGES", "object": "Project Atlas",
                }],
                "metadata": {},
            },
            speaker="user",
            evidence="Alice manages Project Atlas.",
        )
        assert calls == [memory_type]
        assert not any(
            issue["code"] == "relationship_not_supported_by_evidence"
            for issue in result.issues
        )


def test_semantic_verifier_rejects_entity_cooccurrence_without_a_relationship():
    def verifier(evidence, speaker, memory_type, relationships):
        return [{
            "index": 0, "verdict": "insufficient",
            "evidence_quote": "",
            "reason": "Both entities are mentioned, but no relationship is stated.",
        }]

    result = MemoryIntegrityEngine(relationship_verifier=verifier).process(
        {
            "memory_type": "semantic",
            "content": "Python and Google.",
            "entities": [
                {"name": "Python", "type": "Technology"},
                {"name": "Google", "type": "Organization"},
            ],
            "relationships": [{
                "subject": "Python", "predicate": "USES", "object": "Google",
            }],
            "metadata": {},
        },
        speaker="user",
        evidence="Python and Google.",
    )
    assert result.has_blocking_issues
    assert any(
        issue["code"] == "relationship_not_supported_by_evidence"
        for issue in result.issues
    )



def test_semantic_verifier_retries_transient_provider_failure(monkeypatch):
    from instant_memory import llm

    calls = {"count": 0}

    def fake_invoke(_messages):
        calls["count"] += 1
        if calls["count"] < 3:
            raise TimeoutError("temporary provider timeout")
        return type(
            "Response",
            (),
            {
                "content": (
                    '{"results":[{"index":0,"verdict":"supported",'
                    '"evidence_quote":"My age is 19.",'
                    '"reason":"The source states the age."}]}'
                )
            },
        )()

    monkeypatch.setattr(llm.Extractor, "invoke", fake_invoke)
    monkeypatch.setattr(llm.time, "sleep", lambda _seconds: None)

    result = llm.verify_relationship_evidence(
        "My age is 19.",
        "user",
        "personal",
        [{"subject": "User", "predicate": "HAS_AGE", "object": "19"}],
    )

    assert calls["count"] == 3
    assert result[0]["verdict"] == "supported"
    assert result[0]["evidence_quote"] == "My age is 19."


def test_semantic_verifier_retries_malformed_json_response(monkeypatch):
    from instant_memory import llm

    calls = {"count": 0}

    def fake_invoke(_messages):
        calls["count"] += 1
        if calls["count"] == 1:
            return type("Response", (), {"content": "not valid json"})()
        return type(
            "Response",
            (),
            {
                "content": (
                    ' ```json\\n{"results":[{"index":0,'
                    '"verdict":"supported","evidence_quote":"I use Docker.",'
                    '"reason":"The source states the use."}]}\\n```'
                )
            },
        )()

    monkeypatch.setattr(llm.Extractor, "invoke", fake_invoke)
    monkeypatch.setattr(llm.time, "sleep", lambda _seconds: None)

    result = llm.verify_relationship_evidence(
        "I use Docker.",
        "user",
        "personal",
        [{"subject": "User", "predicate": "USES", "object": "Docker"}],
    )

    assert calls["count"] == 2
    assert result[0]["verdict"] == "supported"



@pytest.mark.parametrize(
    ("resource", "purpose"),
    [
        ("Python", "backend development"),
        ("Docker", "containerization"),
        ("React", "frontend development"),
        ("MongoDB", "data storage"),
    ],
)
def test_active_first_person_usage_cannot_be_rewritten_as_resource_world_fact(
    resource,
    purpose,
):
    evidence = f"I use {resource} for {purpose}."
    result = _engine().process(
        {
            "memory_type": "semantic",
            "content": f"{resource} is used for {purpose}.",
            "entities": [
                {"name": resource, "type": "Technology"},
                {"name": purpose.title(), "type": "Concept"},
            ],
            "relationships": [{
                "subject": resource,
                "predicate": "USED_FOR",
                "object": purpose.title(),
            }],
            "semantic_details": {
                "assertion_status": "explicit",
                "supporting_evidence": [evidence],
                "related_memory_ids": [],
            },
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    def verifier(_evidence, _speaker, _memory_type, relationships):
        return [{
            "index": index,
            "verdict": "contradicted",
            "evidence_quote": "",
            "reason": "The source assigns the action to the user, not the resource.",
        } for index, _relation in enumerate(relationships)]

    result = MemoryIntegrityEngine(relationship_verifier=verifier).process(
        {
            "memory_type": "semantic",
            "content": f"{resource} is used for {purpose}.",
            "entities": [
                {"name": resource, "type": "Technology"},
                {"name": purpose.title(), "type": "Concept"},
            ],
            "relationships": [{
                "subject": resource,
                "predicate": "USED_FOR",
                "object": purpose.title(),
            }],
            "semantic_details": {
                "assertion_status": "explicit",
                "supporting_evidence": [evidence],
                "related_memory_ids": [],
            },
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    assert result.has_blocking_issues
    assert any(issue["code"] == "relationship_evidence_contradicted" for issue in result.issues)


def test_elliptical_user_preference_is_verified_semantically_not_by_verb_rules():
    evidence = "prefer light mode when using applications."

    def verifier(_evidence, _speaker, _memory_type, relationships):
        return [{
            "index": index,
            "verdict": "supported",
            "evidence_quote": evidence,
            "reason": "The user uses a first-person elliptical preference statement.",
        } for index, _relation in enumerate(relationships)]

    result = MemoryIntegrityEngine(relationship_verifier=verifier).process(
        {
            "memory_type": "personal",
            "content": "The user prefers light mode when using applications.",
            "entities": [
                {"name": "User", "type": "Person"},
                {"name": "Light Mode", "type": "Concept"},
                {"name": "Applications", "type": "Concept"},
            ],
            "relationships": [
                {"subject": "User", "predicate": "PREFERS", "object": "Light Mode"},
            ],
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    assert not result.has_blocking_issues, result.issues

def test_user_usage_purpose_relations_keep_user_as_subject():
    evidence = "I use Python for backend development."
    result = _engine().process(
        {
            "memory_type": "personal",
            "content": "The user uses Python for backend development.",
            "entities": [
                {"name": "User", "type": "Person"},
                {"name": "Python", "type": "Technology"},
                {"name": "Backend Development", "type": "Concept"},
            ],
            "relationships": [
                {"subject": "User", "predicate": "USES", "object": "Python"},
                {
                    "subject": "User",
                    "predicate": "USES_FOR",
                    "object": "Backend Development",
                },
            ],
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    assert not result.has_blocking_issues, result.issues


def test_passive_resource_purpose_claim_keeps_resource_as_subject():
    evidence = "Python is used for backend development."
    result = _engine().process(
        {
            "memory_type": "semantic",
            "content": evidence,
            "entities": [
                {"name": "Python", "type": "Technology"},
                {"name": "Backend Development", "type": "Concept"},
            ],
            "relationships": [{
                "subject": "Python",
                "predicate": "USED_FOR",
                "object": "Backend Development",
            }],
            "semantic_details": {
                "assertion_status": "explicit",
                "supporting_evidence": [evidence],
                "related_memory_ids": [],
            },
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    assert not result.has_blocking_issues, result.issues


def test_subject_attribution_guard_applies_even_when_jev_says_supported():
    evidence = "I use Docker for containerization."

    def verifier(_evidence, _speaker, _memory_type, relationships):
        return [{
            "index": 0,
            "verdict": "supported",
            "evidence_quote": evidence,
            "reason": "The full statement mentions both concepts.",
        } for _ in relationships]

    result = MemoryIntegrityEngine(relationship_verifier=verifier).process(
        {
            "memory_type": "semantic",
            "content": "Docker is used for containerization.",
            "entities": [
                {"name": "Docker", "type": "Technology"},
                {"name": "Containerization", "type": "Concept"},
            ],
            "relationships": [{
                "subject": "Docker",
                "predicate": "USED_FOR",
                "object": "Containerization",
            }],
            "semantic_details": {
                "assertion_status": "explicit",
                "supporting_evidence": [evidence],
                "related_memory_ids": [],
            },
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    assert result.has_blocking_issues
    assert any(
        issue["code"] == "relationship_subject_not_source_actor"
        for issue in result.issues
    )


@pytest.mark.parametrize(
    ("evidence", "mapping"),
    [
        ("C++ depends on Google.", {"C++": "Google"}),
        ("Backend Development depends on Python.", {"Backend Development": "Python"}),
        ("Backend Development relies on Python.", {"Backend Development": "Python"}),
    ],
)
def test_depends_on_keeps_non_user_direction(evidence, mapping):
    entities = (
        [{"name": key, "type": "Concept"} for key in mapping]
        + [{"name": value, "type": "Technology"} for value in mapping.values()]
    )
    result = _engine().process(
        {
            "memory_type": "personal",
            "content": evidence,
            "entities": entities,
            "relationships": [],
            "metadata": {"depends_on": mapping},
        },
        speaker="user", evidence=evidence,
    )
    assert not result.has_blocking_issues, result.issues
    assert result.memory["metadata"]["depends_on"] == mapping
    assert result.memory["relationships"] == []


def test_depends_on_rejects_reversed_mapping():
    evidence = "Backend Development depends on Python."
    result = _engine().process(
        {
            "memory_type": "personal",
            "content": evidence,
            "entities": [
                {"name": "Backend Development", "type": "Concept"},
                {"name": "Python", "type": "Technology"},
            ],
            "relationships": [],
            "metadata": {"depends_on": {"Python": "Backend Development"}},
        },
        speaker="user", evidence=evidence,
    )
    assert result.has_blocking_issues
    assert any(i["code"] == "dependency_not_supported_by_evidence" for i in result.issues)


def test_depends_on_requires_both_entities():
    result = _engine().process(
        {
            "memory_type": "personal",
            "content": "Backend Development depends on Python.",
            "entities": [{"name": "Backend Development", "type": "Concept"}],
            "relationships": [],
            "metadata": {"depends_on": {"Backend Development": "Python"}},
        },
        speaker="user", evidence="Backend Development depends on Python.",
    )
    assert result.has_blocking_issues
    assert any(i["code"] == "dependency_entity_missing" for i in result.issues)


def test_depends_on_must_be_a_mapping():
    result = _engine().process(
        {
            "memory_type": "personal", "content": "I use Python.",
            "entities": [{"name": "Python", "type": "Technology"}],
            "relationships": [], "metadata": {"depends_on": ["Python"]},
        },
        speaker="user", evidence="I use Python.",
    )
    assert result.has_blocking_issues
    assert any(i["code"] == "dependency_map_invalid" for i in result.issues)


def test_source_level_user_rule_does_not_leak_into_an_unrelated_memory():
    memory = {
        "memory_type": "personal",
        "content": "The user works at Google.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Google", "type": "Organization"},
            {"name": "C++", "type": "Technology"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "WORKS_AT",
            "object": "Google",
        }],
        "metadata": {},
    }

    result = _engine().process(
        memory,
        speaker="user",
        evidence="I work at Google and I use C++ there.",
    )

    assert not result.has_blocking_issues, result.issues
    assert result.memory["relationships"] == [{
        "subject": "User",
        "predicate": "WORKS_AT",
        "object": "Google",
    }]

def test_uses_at_relationship_is_supported_by_resolved_there_context():
    evidence = "I work at Google and I use C++ there."
    result = _engine().process(
        {
            "memory_type": "personal",
            "content": "The user uses C++ at Google.",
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
        },
        speaker="user",
        evidence=evidence,
    )

    assert not result.has_blocking_issues, result.issues
    assert {
        "subject": "User",
        "predicate": "USES_AT",
        "object": "Google",
    } in result.memory["relationships"]


def test_preference_uses_prefers_predicate_without_deterministic_context_edge():
    evidence = "I prefer dark mode when using applications."
    result = _engine().process(
        {
            "memory_type": "personal",
            "content": "The user prefers dark mode when using applications.",
            "entities": [
                {"name": "User", "type": "Person"},
                {"name": "Dark Mode", "type": "Concept"},
                {"name": "Applications", "type": "Concept"},
            ],
            "relationships": [{
                "subject": "User",
                "predicate": "PREFERS",
                "object": "Dark Mode",
            }],
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    assert not result.has_blocking_issues, result.issues
    assert result.memory["relationships"] == [{
        "subject": "User",
        "predicate": "PREFERS",
        "object": "Dark Mode",
    }]
    assert not any(
        relation["predicate"] == "LIKES"
        for relation in result.memory["relationships"]
    )

def test_discovery_receives_source_supported_entities_missing_from_extraction():
    evidence = "I like using dark themes in my applications."
    discovery_inputs = []

    def discoverer(source, speaker, memory_type, entities, existing):
        discovery_inputs.append({item["name"] for item in entities})
        assert source == evidence
        assert speaker == "user"
        assert memory_type == "personal"
        assert "Dark Themes" in {item["name"] for item in entities}
        return []

    def verifier(source, speaker, memory_type, relationships):
        return [{
            "index": index,
            "verdict": "supported",
            "evidence_quote": evidence,
            "reason": "The source supports the extracted preference.",
        } for index, _ in enumerate(relationships)]

    result = MemoryIntegrityEngine(
        relationship_discoverer=discoverer,
        relationship_verifier=verifier,
    ).process(
        {
            "memory_type": "personal",
            "content": "The user likes using dark themes in applications.",
            "entities": [
                {"name": "User", "type": "Person"},
                {"name": "Applications", "type": "Concept"},
            ],
            "relationships": [{
                "subject": "User",
                "predicate": "LIKES",
                "object": "Dark Themes",
            }],
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    assert discovery_inputs
    assert not result.has_blocking_issues, result.issues
    assert {"name": "Dark Themes", "type": "Concept"} in result.memory["entities"]
    assert result.memory["relationships"] == [{
        "subject": "User",
        "predicate": "LIKES",
        "object": "Dark Themes",
    }]


def test_dynamic_relationship_discovery_adds_missing_entity_to_entity_edge():
    evidence = "I prefer dark mode when using applications."
    discovered = []

    def discoverer(source, speaker, memory_type, entities, existing):
        assert source == evidence
        assert speaker == "user"
        assert memory_type == "personal"
        assert {item["name"] for item in entities} >= {"Dark Mode", "Applications"}
        assert len(existing) == 1
        return [{
            "subject": "Dark Mode",
            "predicate": "PREFERRED_WHEN_USING",
            "object": "Applications",
        }]

    def verifier(source, speaker, memory_type, relationships):
        discovered.extend(relationships)
        return [
            {
                "index": index,
                "verdict": "supported",
                "evidence_quote": evidence,
                "reason": "The source explicitly expresses the relationship.",
            }
            for index, _ in enumerate(relationships)
        ]

    result = MemoryIntegrityEngine(
        relationship_discoverer=discoverer,
        relationship_verifier=verifier,
    ).process(
        {
            "memory_type": "personal",
            "content": "The user prefers dark mode when using applications.",
            "entities": [
                {"name": "User", "type": "Person"},
                {"name": "Dark Mode", "type": "Concept"},
                {"name": "Applications", "type": "Concept"},
            ],
            "relationships": [{
                "subject": "User",
                "predicate": "PREFERS",
                "object": "Dark Mode",
            }],
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    assert not result.has_blocking_issues, result.issues
    assert {
        "subject": "Dark Mode",
        "predicate": "PREFERRED_WHEN_USING",
        "object": "Applications",
    } in result.memory["relationships"]
    assert len(discovered) == 2



def test_inverse_has_name_and_name_of_edges_collapse_to_one_fact():
    relationships = [
        {"subject": "User", "predicate": "HAS_NAME", "object": "Alex"},
        {"subject": "Alex", "predicate": "NAME_OF", "object": "User"},
    ]
    repairs = []

    MemoryIntegrityEngine()._deduplicate_relationships(relationships, repairs)

    assert relationships == [
        {"subject": "User", "predicate": "HAS_NAME", "object": "Alex"}
    ]
    assert any(
        repair["rule"] == "remove_duplicate_relationship"
        for repair in repairs
    )


def test_inverse_name_relationship_order_does_not_change_canonical_direction():
    relationships = [
        {"subject": "Alex", "predicate": "NAME_OF", "object": "User"},
        {"subject": "User", "predicate": "HAS_NAME", "object": "Alex"},
    ]
    repairs = []

    MemoryIntegrityEngine()._deduplicate_relationships(relationships, repairs)

    assert relationships == [
        {"subject": "User", "predicate": "HAS_NAME", "object": "Alex"}
    ]
    assert any(
        repair["rule"] == "normalize_inverse_relationship"
        for repair in repairs
    )
