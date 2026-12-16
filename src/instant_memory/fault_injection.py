"""Opt-in client for local, one-shot pipeline fault injection.

This module is inert unless INSTANT_MEMORY_FAULTS_URL is configured.
Never point it at a public service; it is intended only for localhost testing.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any

import requests
from pymongo.errors import ServerSelectionTimeoutError

logger = logging.getLogger("instant_memory.fault_injection")


class DeduplicationUnavailable(RuntimeError):
    """Test-only simulated deduplication infrastructure outage."""


def raise_if_configured(stage: str) -> None:
    """Consume one configured fault and raise the matching stage failure.

    The simulator is deliberately fail-open: if the local control API is down,
    normal application behavior continues unchanged.
    """
    base_url = os.getenv("INSTANT_MEMORY_FAULTS_URL", "").strip().rstrip("/")
    if not base_url:
        return

    token = os.getenv("FAULT_SIMULATOR_TOKEN", "local-test-token")
    try:
        response = requests.post(
            f"{base_url}/__admin/consume/{stage}",
            headers={"X-Fault-Token": token},
            timeout=(0.3, 0.7),
        )
        response.raise_for_status()
        fault: dict[str, Any] = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Fault simulator unavailable; continuing normally: %r", exc)
        return

    if not fault.get("inject"):
        return

    mode = str(fault.get("mode", "error"))
    delay = max(0.0, min(float(fault.get("delay_seconds", 0)), 120.0))
    logger.error("Injecting test fault: stage=%s mode=%s", stage, mode)

    if mode == "crash":
        if os.getenv("INSTANT_MEMORY_ENABLE_CRASH_TESTS", "").strip().casefold() not in {
            "1", "true", "yes", "on"
        }:
            raise RuntimeError(
                "Crash injection is disabled; set INSTANT_MEMORY_ENABLE_CRASH_TESTS=1 "
                "only in a disposable local test process."
            )
        logger.critical(
            "Simulating abrupt process termination at stage=%s; exit_code=86", stage
        )
        os._exit(86)

    if mode == "timeout":
        if delay:
            time.sleep(delay)
        if stage == "storage":
            raise ServerSelectionTimeoutError(
                "Simulated MongoDB ServerSelectionTimeoutError after injected outage."
            )
        raise TimeoutError(f"Simulated {stage} timeout.")

    if stage == "storage":
        raise ServerSelectionTimeoutError(
            "Simulated MongoDB ServerSelectionTimeoutError (fault simulator)."
        )
    if stage == "dedup_engine":
        raise DeduplicationUnavailable(
            "Simulated deduplication engine outage (fault simulator)."
        )
    raise RuntimeError(f"Simulated {stage} failure (fault simulator).")
