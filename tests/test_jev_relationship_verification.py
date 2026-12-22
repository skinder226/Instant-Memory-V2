import json

import pytest
import requests

from instant_memory.deduplication_engine import JevClient, JevError


class FakeResponse:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self.body


def test_jev_dedup_prompt_compares_propositions_not_edge_orientation():
    client = JevClient("test-key")
    payload = client.build_request({
        "incoming": {
            "memory_id": "incoming",
            "content": "Python is the programming language the user likes most.",
            "relationships": [{
                "subject": "Python",
                "predicate": "LIKED_BY",
                "object": "User",
            }],
        },
        "candidates": [{
            "memory_id": "existing",
            "content": "Python is the user's favorite programming language.",
            "relationships": [{
                "subject": "User",
                "predicate": "FAVORITE_LANGUAGE",
                "object": "Python",
            }],
        }],
    })

    task = payload["state"]["task"]
    assert "reversed subject/object orientation" in task
    assert "semantically equivalent" in task
    assert "Shared entities alone are not proof of identity" in task


def test_jev_verifies_each_relationship_and_binds_original_evidence(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["payload"] = kwargs["json"]
        return FakeResponse({
            "answers": {
                "relationship_0": {
                    "choice": "supported",
                    "confidence": 0.97,
                }
            }
        })

    monkeypatch.setattr(
        "instant_memory.deduplication_engine.requests.post",
        fake_post,
    )
    evidence = "I use Docker."
    result = JevClient("test-key").verify_relationships(
        evidence=evidence,
        speaker="user",
        memory_type="personal",
        relationships=[{
            "subject": "User",
            "predicate": "uses",
            "object": "Docker",
        }],
    )

    assert result == [{
        "index": 0,
        "verdict": "supported",
        "confidence": 0.97,
        "reason": "JEv classified the relationship as supported with confidence 0.970.",
        "evidence": evidence,
    }]
    assert captured["payload"]["state"]["source_evidence"] == evidence
    assert "relationship_0" in captured["payload"]["questions"]


def test_jev_is_instructed_to_check_relationships_as_a_consistent_set(monkeypatch):
    captured = {}

    def fake_post(_url, **kwargs):
        captured["payload"] = kwargs["json"]
        return FakeResponse({
            "answers": {
                "relationship_0": {"choice": "supported", "confidence": 0.95},
                "relationship_1": {"choice": "contradicted", "confidence": 0.94},
            }
        })

    monkeypatch.setattr(
        "instant_memory.deduplication_engine.requests.post",
        fake_post,
    )
    result = JevClient("test-key").verify_relationships(
        evidence=(
            "My preference has changed; I now prefer dark mode instead of light mode."
        ),
        speaker="user",
        memory_type="personal",
        relationships=[
            {"subject": "User", "predicate": "PREFERS", "object": "Dark Mode"},
            {"subject": "User", "predicate": "PREFERS", "object": "Light Mode"},
        ],
    )

    task = captured["payload"]["state"]["task"]
    assert "complete relationship set" in task
    assert "explicit correction" in task
    assert captured["payload"]["state"]["speaker_resolution"].find("user -> User") >= 0
    assert "replaces or excludes" in task
    assert [item["verdict"] for item in result] == [
        "supported", "contradicted"
    ]


@pytest.mark.parametrize(
    ("choice", "expected_verdict"),
    [
        ("supported", "supported"),
        ("contradicted", "contradicted"),
        ("insufficient", "insufficient"),
    ],
)
def test_jev_relationship_choice_is_not_overridden_by_low_confidence(
    monkeypatch, choice, expected_verdict
):
    monkeypatch.setattr(
        "instant_memory.deduplication_engine.requests.post",
        lambda *_args, **_kwargs: FakeResponse({
            "answers": {
                "relationship_0": {
                    "choice": choice,
                    "confidence": 0.33,
                }
            }
        }),
    )

    result = JevClient("test-key").verify_relationships(
        evidence="I use Docker.",
        speaker="user",
        memory_type="personal",
        relationships=[{
            "subject": "User",
            "predicate": "USES",
            "object": "Docker",
        }],
    )
    assert result[0]["verdict"] == expected_verdict
    assert result[0]["confidence"] == 0.33


def test_low_confidence_supported_jev_verdicts_allow_source_entailed_relationships(
    monkeypatch,
):
    from instant_memory.memory_integrity_engine import MemoryIntegrityEngine

    evidence = "I prefer dark mode when using applications."
    relationships = [
        {"subject": "User", "predicate": "PREFERS", "object": "Dark Mode"},
        {
            "subject": "Dark Mode",
            "predicate": "PREFERRED_WHEN_USING",
            "object": "Applications",
        },
        {"subject": "User", "predicate": "USES", "object": "Applications"},
    ]

    def fake_post(_url, **_kwargs):
        return FakeResponse({
            "answers": {
                f"relationship_{index}": {
                    "choice": "supported",
                    "confidence": confidence,
                }
                for index, confidence in enumerate((0.33, 0.35, 0.38))
            }
        })

    monkeypatch.setattr(
        "instant_memory.deduplication_engine.requests.post",
        fake_post,
    )
    client = JevClient("test-key")

    def verify(evidence, speaker, memory_type, candidate_relationships):
        return client.verify_relationships(
            evidence=evidence,
            speaker=speaker,
            memory_type=memory_type,
            relationships=candidate_relationships,
        )

    result = MemoryIntegrityEngine(
        relationship_verifier=verify
    ).process(
        {
            "memory_type": "personal",
            "content": "The user prefers dark mode when using applications.",
            "entities": [
                {"name": "User", "type": "Person"},
                {"name": "Dark Mode", "type": "Concept"},
                {"name": "Applications", "type": "Concept"},
            ],
            "relationships": relationships,
            "metadata": {},
        },
        speaker="user",
        evidence=evidence,
    )

    assert not result.has_blocking_issues, result.issues
    assert result.memory["relationships"] == relationships


def test_jev_malformed_response_is_verifier_failure(monkeypatch):
    monkeypatch.setattr(
        "instant_memory.deduplication_engine.requests.post",
        lambda *_args, **_kwargs: FakeResponse({"answers": {}}),
    )

    with pytest.raises(JevError, match="exactly one answer"):
        JevClient("test-key").verify_relationships(
            evidence="I use Docker.",
            speaker="user",
            memory_type="personal",
            relationships=[{
                "subject": "User",
                "predicate": "USES",
                "object": "Docker",
            }],
        )


def test_jev_retries_one_transient_transport_timeout(monkeypatch):
    calls = {"count": 0}

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "answers": {
                    "relationship_0": {
                        "choice": "supported",
                        "confidence": 0.99,
                    }
                }
            }

    def post(*_args, **kwargs):
        calls["count"] += 1
        assert kwargs["timeout"] == (5.0, 20.0)
        if calls["count"] == 1:
            raise requests.ConnectTimeout("temporary TLS handshake timeout")
        return Response()

    monkeypatch.setattr(
        "instant_memory.deduplication_engine.requests.post",
        post,
    )
    monkeypatch.setattr(
        "instant_memory.deduplication_engine.time.sleep",
        lambda _seconds: None,
    )

    result = JevClient(
        "test-key",
        timeout=20.0,
        connect_timeout=5.0,
        max_transport_retries=1,
    ).verify_relationships(
        evidence="I use Docker.",
        speaker="user",
        memory_type="personal",
        relationships=[{
            "subject": "User",
            "predicate": "USES",
            "object": "Docker",
        }],
    )

    assert calls["count"] == 2
    assert result[0]["verdict"] == "supported"


def test_jev_timeout_is_verifier_failure(monkeypatch):
    def timeout(*_args, **_kwargs):
        raise requests.Timeout("test timeout")

    monkeypatch.setattr(
        "instant_memory.deduplication_engine.requests.post",
        timeout,
    )
    with pytest.raises(JevError, match="verification failed"):
        JevClient("test-key").verify_relationships(
            evidence="I use Docker.",
            speaker="user",
            memory_type="personal",
            relationships=[{
                "subject": "User",
                "predicate": "USES",
                "object": "Docker",
            }],
        )


def _blocking_result(memory, code):
    from instant_memory.memory_integrity_engine import IntegrityResult

    return IntegrityResult(
        memory=memory,
        issues=[{
            "code": code,
            "message": "JEv rejected or could not verify this relationship.",
            "path": "relationships[0]",
            "severity": "blocking",
        }],
    )


def test_extraction_is_corrected_and_reverified(monkeypatch):
    from instant_memory import save_mem
    from instant_memory.memory_integrity_engine import IntegrityResult

    memory = {
        "memory_type": "personal",
        "content": "The user likes Python.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Python", "type": "ProgrammingLanguage"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "LIKES",
            "object": "Python",
        }],
        "metadata": {},
    }
    corrected = {
        **memory,
        "content": "The user uses Python.",
        "relationships": [{
            "subject": "User",
            "predicate": "USES",
            "object": "Python",
        }],
    }
    calls = {"verify": 0, "correct": 0}

    class FakeEngine:
        def process(self, candidate, *, speaker, evidence):
            calls["verify"] += 1
            assert evidence == "I use Python."
            if calls["verify"] == 1:
                return _blocking_result(candidate, "relationship_not_supported_by_evidence")
            return IntegrityResult(memory=candidate)

    def fake_invoke(_messages):
        calls["correct"] += 1
        return type(
            "Response",
            (),
            {"content": json.dumps(corrected)},
        )()

    monkeypatch.setattr(save_mem, "_integrity_engine", FakeEngine())
    monkeypatch.setattr(save_mem, "assign_typed_identity", lambda value, user_id: value)
    monkeypatch.setattr(save_mem.Extractor, "invoke", fake_invoke)

    result = save_mem._validate_memory_with_corrections(
        memory,
        user_id="test-user",
        speaker="user",
        original_input="I use Python.",
    )

    assert calls == {"verify": 2, "correct": 1}
    assert result.memory["content"] == "The user uses Python."
    assert result.memory["source"]["evidence"] == "I use Python."
    assert result.memory["metadata"]["integrity_correction_attempts"] == 1


def test_jev_failure_does_not_trigger_groq_correction(monkeypatch):
    from instant_memory import save_mem

    memory = {
        "memory_type": "personal",
        "content": "The user likes Python.",
        "entities": [],
        "relationships": [],
        "metadata": {},
    }
    calls = {"correct": 0}

    class FakeEngine:
        def process(self, candidate, *, speaker, evidence):
            return _blocking_result(
                candidate, "relationship_verification_unavailable"
            )

    def forbidden_correction(_messages):
        calls["correct"] += 1
        raise AssertionError("Groq must not be called after a JEV failure")

    monkeypatch.setattr(save_mem, "_integrity_engine", FakeEngine())
    monkeypatch.setattr(save_mem, "assign_typed_identity", lambda value, user_id: value)
    monkeypatch.setattr(save_mem.Extractor, "invoke", forbidden_correction)

    with pytest.raises(save_mem.RelationshipVerificationUnavailable):
        save_mem._validate_memory_with_corrections(
            memory,
            user_id="test-user",
            speaker="user",
            original_input="I use Python.",
        )
    assert calls["correct"] == 0


def test_correction_loop_stops_after_two_attempts(monkeypatch):
    from instant_memory import save_mem

    memory = {
        "memory_type": "personal",
        "content": "The user likes Python.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Python", "type": "ProgrammingLanguage"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "LIKES",
            "object": "Python",
        }],
        "metadata": {},
    }
    calls = {"verify": 0, "correct": 0}

    class FakeEngine:
        def process(self, candidate, *, speaker, evidence):
            calls["verify"] += 1
            return _blocking_result(
                candidate, "relationship_not_supported_by_evidence"
            )

    def fake_invoke(_messages):
        calls["correct"] += 1
        corrected = {
            **memory,
            "relationships": [{
                "subject": "User",
                "predicate": "USES" if calls["correct"] == 1 else "LIKES",
                "object": "Python",
            }],
        }
        return type("Response", (), {"content": json.dumps(corrected)})()

    monkeypatch.setattr(save_mem, "_integrity_engine", FakeEngine())
    monkeypatch.setattr(save_mem, "assign_typed_identity", lambda value, user_id: value)
    monkeypatch.setattr(save_mem.Extractor, "invoke", fake_invoke)

    with pytest.raises(ValueError, match="after 2 NVIDIA NIM correction attempts"):
        save_mem._validate_memory_with_corrections(
            memory,
            user_id="test-user",
            speaker="user",
            original_input="I use Python.",
        )

    assert calls == {"verify": 3, "correct": 2}


def _integrity_memory():
    return {
        "memory_type": "personal",
        "content": "The user uses Docker.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Docker", "type": "Technology"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "USES",
            "object": "Docker",
        }],
        "metadata": {},
    }


def test_integrity_engine_accepts_jev_verdict_bound_to_exact_source():
    from instant_memory.memory_integrity_engine import MemoryIntegrityEngine

    def verifier(evidence, _speaker, _memory_type, _relationships):
        return [{
            "index": 0,
            "verdict": "supported",
            "evidence": evidence,
            "reason": "JEV supports this claim.",
        }]

    result = MemoryIntegrityEngine(
        relationship_verifier=verifier
    ).process(
        _integrity_memory(),
        speaker="user",
        evidence="I use Docker.",
    )

    assert not result.has_blocking_issues
    assert not any(
        issue["code"] == "relationship_verification_unavailable"
        for issue in result.issues
    )


def test_malformed_verifier_output_is_unavailable_not_extraction_rejection():
    from instant_memory.memory_integrity_engine import MemoryIntegrityEngine

    def malformed_verifier(_evidence, _speaker, _memory_type, _relationships):
        return [{
            "index": 7,
            "verdict": "supported",
            "evidence": "I use Docker.",
        }]

    result = MemoryIntegrityEngine(
        relationship_verifier=malformed_verifier
    ).process(
        _integrity_memory(),
        speaker="user",
        evidence="I use Docker.",
    )

    assert result.has_blocking_issues
    assert any(
        issue["code"] == "relationship_verification_unavailable"
        for issue in result.issues
    )
    assert not any(
        issue["code"] == "relationship_not_supported_by_evidence"
        for issue in result.issues
    )


def test_jev_missing_api_key_is_a_verifier_failure():
    with pytest.raises(JevError, match="OPENROUTER_API_KEY"):
        JevClient("").verify_relationships(
            evidence="I use Docker.",
            speaker="user",
            memory_type="personal",
            relationships=[{
                "subject": "User",
                "predicate": "USES",
                "object": "Docker",
            }],
        )


def test_correction_cannot_bypass_jev_by_dropping_rejected_relationship(monkeypatch):
    from instant_memory import save_mem

    memory = {
        "memory_type": "personal",
        "content": "The user likes Python.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Python", "type": "Technology"},
        ],
        "relationships": [{
            "subject": "User",
            "predicate": "LIKES",
            "object": "Python",
        }],
        "metadata": {},
    }
    corrected = {
        **memory,
        "relationships": [],
    }
    calls = {"verify": 0, "correct": 0}

    class FakeEngine:
        def process(self, candidate, *, speaker, evidence):
            calls["verify"] += 1
            return _blocking_result(
                candidate, "relationship_not_supported_by_evidence"
            )

    def fake_invoke(_messages):
        calls["correct"] += 1
        return type("Response", (), {"content": json.dumps(corrected)})()

    monkeypatch.setattr(save_mem, "_integrity_engine", FakeEngine())
    monkeypatch.setattr(save_mem, "assign_typed_identity", lambda value, user_id: value)
    monkeypatch.setattr(save_mem.Extractor, "invoke", fake_invoke)

    with pytest.raises(ValueError, match="after 2 NVIDIA NIM correction attempts"):
        save_mem._validate_memory_with_corrections(
            memory,
            user_id="test-user",
            speaker="user",
            original_input="I like Python.",
        )

    # Invalid model output consumes one correction attempt but does not
    # terminate the pipeline before the configured retry budget is used.
    assert calls == {"verify": 3, "correct": 2}


def test_correction_may_change_relationship_count_but_preserves_jev_approved_edges(monkeypatch):
    from instant_memory import save_mem
    from instant_memory.memory_integrity_engine import IntegrityResult

    memory = {
        "memory_type": "personal",
        "content": "The user works at Google and uses Python for backend development.",
        "entities": [
            {"name": "User", "type": "Person"},
            {"name": "Google", "type": "Organization"},
            {"name": "Python", "type": "Technology"},
            {"name": "Backend Development", "type": "Concept"},
        ],
        "relationships": [
            {"subject": "User", "predicate": "WORKS_AT", "object": "Google"},
            {"subject": "User", "predicate": "LIKES", "object": "Python"},
        ],
        "metadata": {},
    }
    corrected = {
        **memory,
        "relationships": [
            {"subject": "User", "predicate": "WORKS_AT", "object": "Google"},
            {"subject": "User", "predicate": "USES", "object": "Python"},
            {
                "subject": "User",
                "predicate": "USES_FOR",
                "object": "Backend Development",
            },
        ],
    }
    calls = {"verify": 0, "correct": 0}

    class FakeEngine:
        def process(self, candidate, *, speaker, evidence):
            calls["verify"] += 1
            assert evidence == "I work at Google and use Python for backend development."
            if calls["verify"] == 1:
                return IntegrityResult(
                    memory=candidate,
                    issues=[{
                        "code": "relationship_not_supported_by_evidence",
                        "message": "The LIKES relation is not supported.",
                        "path": "relationships[1]",
                        "severity": "blocking",
                    }],
                )
            return IntegrityResult(memory=candidate)

    def fake_invoke(_messages):
        calls["correct"] += 1
        return type("Response", (), {"content": json.dumps(corrected)})()

    monkeypatch.setattr(save_mem, "_integrity_engine", FakeEngine())
    monkeypatch.setattr(save_mem, "assign_typed_identity", lambda value, user_id: value)
    monkeypatch.setattr(save_mem.Extractor, "invoke", fake_invoke)

    result = save_mem._validate_memory_with_corrections(
        memory,
        user_id="test-user",
        speaker="user",
        original_input="I work at Google and use Python for backend development.",
    )

    assert calls == {"verify": 2, "correct": 1}
    assert result.memory["relationships"] == corrected["relationships"]
    assert result.memory["metadata"]["integrity_correction_attempts"] == 1

def test_correction_uses_expanded_relationship_list_for_dynamic_jev_indexes(monkeypatch):
    from instant_memory import save_mem
    from instant_memory.memory_integrity_engine import IntegrityResult

    original = {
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
    }
    expanded = {
        **original,
        "relationships": [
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
            {
                "subject": "Applications",
                "predicate": "UNSUPPORTED_TEST_EDGE",
                "object": "User",
            },
        ],
    }
    corrected = {
        **expanded,
        "relationships": expanded["relationships"][:2],
    }
    calls = {"verify": 0, "correct": 0}
    correction_prompt = {}

    class FakeEngine:
        def process(self, candidate, *, speaker, evidence):
            calls["verify"] += 1
            assert evidence == "I prefer dark mode when using applications."
            if calls["verify"] == 1:
                return IntegrityResult(
                    memory=expanded,
                    issues=[{
                        "code": "relationship_not_supported_by_evidence",
                        "message": "The third relationship is unsupported.",
                        "path": "relationships[2]",
                        "severity": "blocking",
                    }],
                )
            return IntegrityResult(memory=candidate)

    def fake_invoke(messages):
        calls["correct"] += 1
        correction_prompt.update(json.loads(messages[1][1]))
        return type("Response", (), {"content": json.dumps(corrected)})()

    monkeypatch.setattr(save_mem, "_integrity_engine", FakeEngine())
    monkeypatch.setattr(save_mem, "assign_typed_identity", lambda value, user_id: value)
    monkeypatch.setattr(save_mem.Extractor, "invoke", fake_invoke)

    result = save_mem._validate_memory_with_corrections(
        original,
        user_id="test-user",
        speaker="user",
        original_input="I prefer dark mode when using applications.",
    )

    assert calls == {"verify": 2, "correct": 1}
    assert len(correction_prompt["rejected_extraction"]["relationships"]) == 3
    assert result.memory["relationships"] == corrected["relationships"]
    assert result.memory["metadata"]["integrity_correction_attempts"] == 1

