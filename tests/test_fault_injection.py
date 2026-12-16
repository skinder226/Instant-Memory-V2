import json

import pytest
from pymongo.errors import ServerSelectionTimeoutError
from fastapi.testclient import TestClient

from instant_memory import fault_injection, fault_simulator, recovery_queue


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_fault_injection_is_disabled_without_control_url(monkeypatch):
    monkeypatch.delenv("INSTANT_MEMORY_FAULTS_URL", raising=False)
    monkeypatch.setattr(
        fault_injection.requests,
        "post",
        lambda *_args, **_kwargs: pytest.fail("No API call should be made."),
    )

    fault_injection.raise_if_configured("dedup_engine")


def test_deduplication_fault_is_injected_once(monkeypatch):
    monkeypatch.setenv("INSTANT_MEMORY_FAULTS_URL", "http://127.0.0.1:8765")
    monkeypatch.setattr(
        fault_injection.requests,
        "post",
        lambda *_args, **_kwargs: _Response({
            "inject": True,
            "mode": "error",
            "remaining": 0,
        }),
    )

    with pytest.raises(fault_injection.DeduplicationUnavailable):
        fault_injection.raise_if_configured("dedup_engine")


def test_storage_fault_uses_a_mongodb_connection_error(monkeypatch):
    monkeypatch.setenv("INSTANT_MEMORY_FAULTS_URL", "http://127.0.0.1:8765")
    monkeypatch.setattr(
        fault_injection.requests,
        "post",
        lambda *_args, **_kwargs: _Response({
            "inject": True,
            "mode": "error",
            "remaining": 0,
        }),
    )

    with pytest.raises(ServerSelectionTimeoutError, match="Simulated MongoDB"):
        fault_injection.raise_if_configured("storage")


def test_mock_extractor_returns_a_source_grounded_memory():
    content = fault_simulator._mock_chat_content(
        "extract memories from the user input",
        "I use Python for backend development.",
    )
    decoded = json.loads(content)
    memory = decoded["memories"][0]

    assert memory["memory_type"] == "semantic"
    assert memory["relationships"] == [{
        "subject": "User",
        "predicate": "STATES",
        "object": "I use Python for backend development.",
    }]
    assert memory["semantic_details"]["supporting_evidence"] == [
        "I use Python for backend development."
    ]


def test_mock_extractor_routes_entity_and_relationship_discovery_prompts():
    assert json.loads(fault_simulator._mock_chat_content(
        "you extract graph entities", "some input"
    )) == {"entities": []}
    assert json.loads(fault_simulator._mock_chat_content(
        "relationship-completion extractor", "some input"
    )) == {"relationships": []}


def test_mock_judge_builds_typed_answers_for_every_question():
    questions = {
        "relationship_0": {},
        "relationship_1": {},
        "action": {},
        "target_memory_id": {},
    }
    answers = fault_simulator._mock_judge_answers(questions)

    assert set(answers) == set(questions)
    assert answers["relationship_0"]["choice"] == "supported"
    assert answers["action"]["choice"] == "coexist"
    assert answers["target_memory_id"]["choice"] == "none"
    assert all(value["confidence"] == 0.99 for value in answers.values())


def test_deduplication_timeout_is_not_misclassified_as_judge_failure():
    stage, service = recovery_queue.classify_failure(
        TimeoutError("Simulated dedup_engine timeout")
    )
    assert (stage, service) == ("dedup", "dedup_engine")


def test_retry_pending_now_clears_crashed_worker_lease(tmp_path):
    path = tmp_path / "fault-test-recovery.sqlite3"
    job_id = recovery_queue.enqueue_input(
        "fault-test-user", "A crash recovery test.", path=path
    )
    with recovery_queue._connect(path) as db:
        db.execute(
            """
            UPDATE recovery_jobs
            SET status='processing', lease_until=9999999999,
                lease_token='abandoned-token', next_retry_at=9999999999
            WHERE job_id=?
            """,
            (job_id,),
        )

    assert recovery_queue.retry_pending_now(path=path) == 1
    item = recovery_queue.list_pending(path=path)[0]

    assert item["job_id"] == job_id
    assert item["status"] == "unverified"
    assert item["next_retry_at"] == 0



def test_crash_injection_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("INSTANT_MEMORY_FAULTS_URL", "http://127.0.0.1:8765")
    monkeypatch.delenv("INSTANT_MEMORY_ENABLE_CRASH_TESTS", raising=False)
    monkeypatch.setattr(
        fault_injection.requests,
        "post",
        lambda *_args, **_kwargs: _Response({
            "inject": True,
            "mode": "crash",
            "remaining": 0,
        }),
    )

    with pytest.raises(RuntimeError, match="Crash injection is disabled"):
        fault_injection.raise_if_configured("dedup_engine")


def test_crash_injection_uses_exit_code_86_when_enabled(monkeypatch):
    class SimulatedExit(Exception):
        pass

    monkeypatch.setenv("INSTANT_MEMORY_FAULTS_URL", "http://127.0.0.1:8765")
    monkeypatch.setenv("INSTANT_MEMORY_ENABLE_CRASH_TESTS", "1")
    monkeypatch.setattr(
        fault_injection.requests,
        "post",
        lambda *_args, **_kwargs: _Response({
            "inject": True,
            "mode": "crash",
            "remaining": 0,
        }),
    )

    def fake_exit(code):
        raise SimulatedExit(code)

    monkeypatch.setattr(fault_injection.os, "_exit", fake_exit)
    with pytest.raises(SimulatedExit) as error:
        fault_injection.raise_if_configured("dedup_engine")
    assert error.value.args == (86,)



def test_local_mock_api_implements_chat_and_openrouter_decisions_contracts():
    client = TestClient(fault_simulator.app)
    headers = {"X-Fault-Token": fault_simulator._TOKEN}

    chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "local-mock-model",
            "messages": [
                {"role": "system", "content": "Extract memories from the input."},
                {"role": "user", "content": "I use Python."},
            ],
        },
    )
    assert chat.status_code == 200
    assert json.loads(chat.json()["choices"][0]["message"]["content"])["memories"]

    judge = client.post(
        "/api/alpha/decisions",
        json={"questions": {"relationship_0": {}, "action": {}, "target_memory_id": {}}},
    )
    assert judge.status_code == 200
    answers = judge.json()["answers"]
    assert answers["relationship_0"]["choice"] == "supported"
    assert answers["action"]["choice"] == "coexist"
    assert answers["target_memory_id"]["choice"] == "none"

    client.post("/__admin/reset", headers=headers)


def test_local_mock_api_consumes_provider_fault_only_the_configured_number_of_times():
    client = TestClient(fault_simulator.app)
    headers = {"X-Fault-Token": fault_simulator._TOKEN}
    configured = client.post(
        "/__admin/faults/judge_model",
        headers=headers,
        json={"mode": "http_503", "times": 1},
    )
    assert configured.status_code == 200

    request_body = {"questions": {"relationship_0": {}}}
    first = client.post("/api/alpha/decisions", json=request_body)
    second = client.post("/api/alpha/decisions", json=request_body)

    assert first.status_code == 503
    assert second.status_code == 200
    client.post("/__admin/reset", headers=headers)
