import pytest

from instant_memory.config import _embed_with_retry


def test_google_embedding_retries_transient_disconnect(monkeypatch):
    attempts = 0
    delays = []

    def embed():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError(
                "Error embedding content: Server disconnected without sending a response."
            )
        return [0.1, 0.2]

    monkeypatch.setattr("instant_memory.config.time.sleep", delays.append)

    assert _embed_with_retry(embed) == [0.1, 0.2]
    assert attempts == 2
    assert delays == [0.5]


def test_google_embedding_does_not_retry_permanent_error(monkeypatch):
    attempts = 0

    def embed():
        nonlocal attempts
        attempts += 1
        raise ValueError("Invalid embedding input")

    monkeypatch.setattr(
        "instant_memory.config.time.sleep",
        lambda _delay: pytest.fail("Permanent errors must not be retried."),
    )

    with pytest.raises(ValueError, match="Invalid embedding input"):
        _embed_with_retry(embed)
    assert attempts == 1
