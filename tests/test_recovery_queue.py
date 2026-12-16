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

    with recovery_queue._connect(path) as db:
        db.execute("UPDATE recovery_jobs SET next_retry_at=0 WHERE job_id=?", (job_id,))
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


def test_judge_rejection_is_terminal_and_not_unverified(tmp_path):
    path = tmp_path / "recovery.sqlite3"
    job_id = recovery_queue.enqueue_input("user-1", "Unsupported fact.", path=path)
    recovery_queue.mark_rejected(job_id, "Judge rejected unsupported relationship.", path=path)
    with recovery_queue._connect(path) as db:
        row = db.execute(
            "SELECT status,failed_stage,failed_service,rejection_reason FROM recovery_jobs WHERE job_id=?",
            (job_id,),
        ).fetchone()
    assert row["status"] == "rejected"
    assert row["failed_stage"] == "verification"
    assert row["failed_service"] == "judge_model"
    assert "unsupported relationship" in row["rejection_reason"]


def test_database_timeout_is_not_misclassified_as_judge_failure():
    stage, service = recovery_queue.classify_failure(
        RuntimeError("ServerSelectionTimeoutError: MongoDB unavailable")
    )
    assert (stage, service) == ("storage", "storage")


def test_jev_outage_is_classified_as_verification_infrastructure_failure():
    stage, service = recovery_queue.classify_failure(
        RuntimeError("RelationshipVerificationUnavailable: OpenRouter timeout")
    )
    assert (stage, service) == ("verification", "judge_model")
