from instant_memory import recovery_queue


def test_durable_queue_records_and_completes_input(tmp_path):
    path = tmp_path / "recovery.sqlite3"
    job_id = recovery_queue.enqueue_input(
        "user-1", "I use Python.", path=path
    )
    pending = recovery_queue.list_pending(path=path)
    assert len(pending) == 1
    assert pending[0]["job_id"] == job_id
    assert pending[0]["failed_stage"] == "extraction"
    assert pending[0]["failed_service"] == "extractor"

    claimed = recovery_queue.claim_due(path=path)
    assert len(claimed) == 1
    assert claimed[0]["payload"]["raw_input"] == "I use Python."
    recovery_queue.complete(job_id, path=path)
    assert recovery_queue.status_snapshot(path=path)["totals"]["completed"] == 1


def test_recovery_queue_idempotency_key_prevents_duplicate_intake(tmp_path):
    path = tmp_path / "recovery.sqlite3"
    first = recovery_queue.enqueue_input(
        "user-1", "Remember this.", idempotency_key="request-1", path=path
    )
    second = recovery_queue.enqueue_input(
        "user-1", "Remember this.", idempotency_key="request-1", path=path
    )
    assert first == second
    assert len(recovery_queue.list_pending(path=path)) == 1


def test_failed_job_records_stage_service_and_retry_metadata(tmp_path):
    path = tmp_path / "recovery.sqlite3"
    job_id = recovery_queue.enqueue_input("user-1", "Fact.", path=path)
    recovery_queue.mark_failed(
        job_id, stage="extraction", service="extractor",
        error=TimeoutError("provider timed out"), path=path,
    )
    item = recovery_queue.list_pending(path=path)[0]
    assert item["status"] == "unverified"
    assert item["failed_stage"] == "extraction"
    assert item["failed_service"] == "extractor"
    assert item["error_type"] == "TimeoutError"
    assert item["retry_count"] == 1
    assert item["last_attempt_at"] is not None
