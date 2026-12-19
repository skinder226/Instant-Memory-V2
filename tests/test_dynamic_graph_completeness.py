from instant_memory.memory_integrity_engine import MemoryIntegrityEngine


def _supported_verifier(evidence, _speaker, _memory_type, relationships):
    return [
        {
            "index": index,
            "verdict": "supported",
            "evidence": evidence,
            "reason": "The exact relationship is supported by the source.",
        }
        for index, _relationship in enumerate(relationships)
    ]


def test_dynamic_discovery_recovers_purpose_entity_and_edge():
    evidence = "I use Python for backend development."

    def discover_entities(_evidence, _speaker, _memory_type, existing):
        assert {item["name"] for item in existing} == {"User", "Python"}
        return [{"name": "Backend Development", "type": "Concept"}]

    def discover_relationships(_evidence, _speaker, _memory_type, entities, existing):
        assert "Backend Development" in {item["name"] for item in entities}
        return [{
            "subject": "Python",
            "predicate": "USED_FOR",
            "object": "Backend Development",
        }]

    result = MemoryIntegrityEngine(
        relationship_verifier=_supported_verifier,
        relationship_discoverer=discover_relationships,
        entity_discoverer=discover_entities,
    ).process(
        {
            "memory_type": "personal",
            "content": "The user uses Python for backend development.",
            "entities": [
                {"name": "User", "type": "Person"},
                {"name": "Python", "type": "ProgrammingLanguage"},
            ],
            "relationships": [{
                "subject": "User",
                "predicate": "USES",
                "object": "Python",
            }],
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    assert not result.has_blocking_issues, result.issues
    assert {
        "subject": "User", "predicate": "USES", "object": "Python"
    } in result.memory["relationships"]
    assert {
        "subject": "Python",
        "predicate": "USED_FOR",
        "object": "Backend Development",
    } in result.memory["relationships"]
    assert {"name": "Backend Development", "type": "Concept"} in result.memory["entities"]


def test_dynamic_discovery_recovers_preference_context_without_changing_actor():
    evidence = "I prefer dark mode when using applications."

    def discover_entities(_evidence, _speaker, _memory_type, existing):
        return [
            {"name": "Dark Mode", "type": "Concept"},
            {"name": "Applications", "type": "Application"},
        ]

    def discover_relationships(_evidence, _speaker, _memory_type, entities, existing):
        names = {item["name"] for item in entities}
        assert {"User", "Dark Mode", "Applications"}.issubset(names)
        return [
            {
                "subject": "User",
                "predicate": "PREFERS",
                "object": "Dark Mode",
            },
            {
                "subject": "Dark Mode",
                "predicate": "PREFERRED_WHEN_USING",
                "object": "Applications",
            },
        ]

    result = MemoryIntegrityEngine(
        relationship_verifier=_supported_verifier,
        relationship_discoverer=discover_relationships,
        entity_discoverer=discover_entities,
    ).process(
        {
            "memory_type": "personal",
            "content": "The user prefers dark mode when using applications.",
            "entities": [{"name": "User", "type": "Person"}],
            "relationships": [],
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    expected = [
        {"subject": "User", "predicate": "PREFERS", "object": "Dark Mode"},
        {
            "subject": "Dark Mode",
            "predicate": "PREFERRED_WHEN_USING",
            "object": "Applications",
        },
    ]
    assert not result.has_blocking_issues, result.issues
    assert result.memory["relationships"] == expected
    assert not any(
        relation["subject"] == "User"
        and relation["predicate"] == "USES"
        and relation["object"] == "Applications"
        for relation in result.memory["relationships"]
    )


def test_personal_memory_with_no_discovered_relationship_is_not_verified():
    result = MemoryIntegrityEngine(
        relationship_verifier=_supported_verifier,
        relationship_discoverer=lambda *_args: [],
        entity_discoverer=lambda *_args: [],
    ).process(
        {
            "memory_type": "personal",
            "content": "The user prefers dark mode when using applications.",
            "entities": [{"name": "User", "type": "Person"}],
            "relationships": [],
            "metadata": {},
        },
        speaker="user",
        evidence="I prefer dark mode when using applications.",
    )

    assert result.has_blocking_issues
    assert any(
        issue["code"] == "personal_relationship_missing"
        and issue["severity"] == "blocking"
        for issue in result.issues
    )
