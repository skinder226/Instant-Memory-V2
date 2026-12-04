import pytest

from instant_memory.deduplication_engine import JevClient, JevError


@pytest.fixture
def payload():
    return {
        "incoming": {
            "memory_id": "incoming",
            "content": "The user's name is Skinder.",
            "summary": "User's name is Skinder.",
            "relationships": [
                {"subject": "User", "predicate": "HAS_NAME", "object": "Skinder"}
            ],
        },
        "candidates": [
            {
                "memory_id": "existing",
                "content": "The user's name is Fasil.",
                "summary": "User's name is Fasil.",
                "relationships": [
                    {"subject": "User", "predicate": "HAS_NAME", "object": "Fasil"}
                ],
            }
        ],
    }


def test_build_request_uses_openrouter_decisions_schema(payload):
    client = JevClient("secret")

    request_payload = client.build_request(payload)

    assert request_payload["model"] == "typesafe/jev-1.14"
    assert request_payload["state"]["incoming_memory"]["memory_id"] == "incoming"
    assert request_payload["state"]["candidate_memories"][0]["memory_id"] == "existing"
    assert request_payload["questions"]["action"]["type"] == "choice"
    assert request_payload["questions"]["action"]["criteria"]["supersede"]
    assert request_payload["questions"]["target_memory_id"]["criteria"]["existing"]
    assert "messages" not in request_payload


def test_decide_parses_typed_answers_and_validates_target(monkeypatch, payload):
    client = JevClient("secret")
    captured = {}

    class _Response:
        status_code = 200

        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {
                "answers": {
                    "action": {
                        "type": "choice",
                        "choice": "supersede",
                        "confidence": 0.96,
                    },
                    "target_memory_id": {
                        "type": "choice",
                        "choice": "existing",
                        "confidence": 0.93,
                    },
                }
            }

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return _Response()

    monkeypatch.setattr("instant_memory.deduplication_engine.requests.post", fake_post)

    result = client.decide(payload)

    assert captured["url"] == "https://openrouter.ai/api/alpha/decisions"
    assert captured["json"]["model"] == "typesafe/jev-1.14"
    assert captured["timeout"] == 60.0
    assert result == {
        "action": "supersede",
        "target_memory_id": "existing",
        "confidence": 0.93,
        "explanation": (
            "JEv selected this action based on the incoming memory and "
            "provided candidates."
        ),
    }


def test_decide_rejects_target_not_in_candidate_list(monkeypatch, payload):
    class _Response:
        status_code = 200

        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {
                "answers": {
                    "action": {"choice": "update", "confidence": 0.95},
                    "target_memory_id": {
                        "choice": "not-a-candidate",
                        "confidence": 0.95,
                    },
                }
            }

    def fake_post(url, **kwargs):
        assert url == JevClient.DEFAULT_URL
        assert kwargs["json"]["model"] == JevClient.DEFAULT_MODEL
        return _Response()

    monkeypatch.setattr(
        "instant_memory.deduplication_engine.requests.post", fake_post
    )

    with pytest.raises(JevError, match="outside the candidate set"):
        JevClient("secret").decide(payload)


def test_decide_reports_unauthorized_key_without_exposing_it(monkeypatch, payload):
    class _Response:
        status_code = 401

    def fake_post(url, **kwargs):
        assert url == JevClient.DEFAULT_URL
        assert kwargs["headers"]["Authorization"] == "Bearer secret"
        return _Response()

    monkeypatch.setattr(
        "instant_memory.deduplication_engine.requests.post", fake_post
    )

    with pytest.raises(JevError, match="HTTP 401") as error:
        JevClient("secret").decide(payload)

    assert "secret" not in str(error.value)
