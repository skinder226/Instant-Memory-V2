"""Terminal entry point and extraction pipeline for Instant-Memory.

The pipeline has two deduplication layers:
1. Extracted memories are deduplicated within the current input before MongoDB.
2. The durable engine checks each memory against the user's existing memories.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import atexit
import select
import sys
import threading
import time
import traceback
from copy import deepcopy
from typing import Any
from .memory_integrity_engine import MemoryIntegrityEngine
from .identity_resolution import assign_typed_identity
from dotenv import load_dotenv
from rapidfuzz import fuzz
from rich import print

from .diagnostics import timed_stage

from .factories.memory_factory import MemoryFactory
from .llm import Extractor, discover_missing_relationships
from .memory_service import (
    analyze_existing_memories,
    defer_invalid_review_answer,
    expire_pending_review,
    list_reviews,
    mark_review_prompted,
    next_due_review,
    resolve_review,
    save_memory as save_memory_to_engine,
    seconds_until_next_review,
    skip_pending_review,
)
from .prompt import MEMORY_EXTRACTION_PROMPT
from .memory_type_utils import canonical_type_identity
from .deduplication_engine import (
    JevClient,
    REVIEW_ANSWER_TIMEOUT,
    _is_explicit_correction,
    _normalise,
    _normalise_entity,
    _dedup_predicate,
    normalize_relationship_predicate,
)

load_dotenv()

# Make retry warnings and stage timings visible when running the terminal
# entry point. Existing application logging configuration is not overridden.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

_background_stop = threading.Event()
_background_thread: threading.Thread | None = None
_background_lock = threading.Lock()
logger = logging.getLogger(__name__)
def _verify_relationships_with_jev(
    evidence: str,
    speaker: str,
    memory_type: str,
    relationships: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Use the configured JEV Decisions model for semantic relationship checks."""
    timeout = float(os.getenv("JEV_TIMEOUT_SECONDS", "60"))
    client = JevClient(
        os.getenv("OPENROUTER_API_KEY", ""),
        url=os.getenv(
            "JEV_API_URL", JevClient.DEFAULT_URL
        ),
        model=os.getenv("JEV_MODEL", JevClient.DEFAULT_MODEL),
        timeout=timeout,
    )
    started = time.monotonic()
    logger.info(
        "JEV verification started: memory_type=%s relationships=%d timeout=%.1fs",
        memory_type, len(relationships), timeout,
    )
    try:
        with timed_stage("JEv relationship verification", detail=f"{len(relationships)} relationship(s)"):
            result = client.verify_relationships(
                evidence=evidence,
                speaker=speaker,
                memory_type=memory_type,
                relationships=relationships,
            )
    except Exception:
        logger.exception(
            "JEV verification failed after %.2fs (memory_type=%s).",
            time.monotonic() - started, memory_type,
        )
        raise
    logger.info(
        "JEV verification completed: memory_type=%s relationships=%d ms=%d",
        memory_type, len(relationships), int((time.monotonic() - started) * 1000),
    )
    return result


_integrity_engine = MemoryIntegrityEngine(
    relationship_verifier=_verify_relationships_with_jev,
    relationship_discoverer=discover_missing_relationships,
)


class RelationshipVerificationUnavailable(RuntimeError):
    """Raised when JEV cannot provide a trustworthy verification result."""


def _correct_extracted_memory(
    *,
    original_input: str,
    rejected_memory: dict[str, Any],
    verifier_feedback: list[dict[str, Any]],
    correction_attempt: int,
) -> dict[str, Any]:
    """Ask NVIDIA NIM to correct one rejected extraction using the original evidence."""
    messages = [
        (
            "system",
            "You correct one extracted memory for an evidence-grounded memory "
            "system. The original user input is the only source of truth. Fix "
            "only the specific unsupported or contradicted claims identified in "
            "the verifier feedback. Do not add facts, infer missing details, or "
            "change unrelated fields. Preserve the memory type and all supported "
            "details. Return exactly one complete memory JSON object and no "
            "markdown or explanation.",
        ),
        (
            "human",
            json.dumps(
                {
                    "original_user_input": original_input,
                    "rejected_extraction": rejected_memory,
                    "jev_feedback": verifier_feedback,
                    "correction_attempt": correction_attempt,
                    "maximum_correction_attempts": 2,
                },
                ensure_ascii=False,
                default=str,
            ),
        ),
    ]
    response = Extractor.invoke(messages)
    content = response.content if hasattr(response, "content") else response
    if isinstance(content, list):
        content = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )
    if not isinstance(content, str):
        raise ValueError("NVIDIA NIM correction returned a non-text response.")
    cleaned = re.sub(
        r"^\s*\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$",
        "",
        content.strip(),
        flags=re.IGNORECASE,
    )
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("NVIDIA NIM correction did not return a JSON object.")
    corrected, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    if not isinstance(corrected, dict):
        raise ValueError("NVIDIA NIM correction must return exactly one memory object.")
    return corrected


def _validate_memory_with_corrections(
    memory: dict[str, Any],
    *,
    user_id: str,
    speaker: str,
    original_input: str,
):
    """Validate once, correct at most twice, and re-run JEV after each correction."""
    candidate = deepcopy(memory)
    for correction_attempt in range(3):
        candidate = assign_typed_identity(candidate, user_id=user_id)
        integrity_result = _integrity_engine.process(
            candidate,
            speaker=speaker,
            evidence=original_input,
        )
        blocking = [
            issue for issue in integrity_result.issues
            if issue.get("severity") == "blocking"
        ]
        if not blocking:
            metadata = integrity_result.memory.setdefault("metadata", {})
            if isinstance(metadata, dict):
                metadata["integrity_correction_attempts"] = correction_attempt
            return integrity_result

        unavailable_codes = {
            "relationship_verification_unavailable",
            "relationship_discovery_unavailable",
        }
        if any(issue.get("code") in unavailable_codes for issue in blocking):
            details = "; ".join(
                issue.get("message", "Relationship discovery or verification unavailable")
                for issue in blocking
                if issue.get("code") in unavailable_codes
            )
            # Provider outages are infrastructure failures, not bad extraction.
            # Never send them through the NVIDIA NIM correction loop.
            raise RelationshipVerificationUnavailable(details)

        unsupported = [
            issue for issue in blocking
            if issue.get("code") == "relationship_not_supported_by_evidence"
        ]
        if len(unsupported) != len(blocking):
            details = "; ".join(
                f"{issue.get('code')}: {issue.get('message')}"
                for issue in blocking
            )
            raise ValueError(f"Memory integrity validation failed: {details}")

        if correction_attempt >= 2:
            details = "; ".join(
                issue.get("message", "Relationship was not verified")
                for issue in unsupported
            )
            raise ValueError(
                "Memory rejected after 2 NVIDIA NIM correction attempts; "
                f"JEV still did not verify the extraction: {details}"
            )

        # JEV issue paths index the integrity engine's expanded, normalized
        # relationship list (including dynamically discovered edges), not the
        # original NVIDIA NIM extraction. Use that exact validated snapshot for the
        # correction prompt and preservation checks.
        rejected_memory = integrity_result.memory
        previous_relationships = rejected_memory.get("relationships")
        logger.warning(
            "JEV rejected relationship(s) before correction: attempt=%s issues=%s relationships=%s",
            correction_attempt + 1,
            [
                {
                    "path": issue.get("path"),
                    "code": issue.get("code"),
                    "message": issue.get("message"),
                }
                for issue in unsupported
            ],
            [
                {
                    "index": index,
                    "subject": item.get("subject"),
                    "predicate": item.get("predicate"),
                    "object": item.get("object"),
                }
                for index, item in enumerate(previous_relationships or [])
                if isinstance(item, dict)
            ],
        )
        candidate = _correct_extracted_memory(
            original_input=original_input,
            rejected_memory=rejected_memory,
            verifier_feedback=unsupported,
            correction_attempt=correction_attempt + 1,
        )
        corrected_for_log = candidate.get("relationships")
        logger.warning(
            "NVIDIA NIM correction relationship output: attempt=%s relationships=%s",
            correction_attempt + 1,
            [
                {
                    "index": index,
                    "subject": item.get("subject"),
                    "predicate": item.get("predicate"),
                    "object": item.get("object"),
                }
                for index, item in enumerate(corrected_for_log or [])
                if isinstance(item, dict)
            ],
        )
        corrected_relationships = candidate.get("relationships")
        if (
            candidate.get("memory_type") != rejected_memory.get("memory_type")
            or not isinstance(previous_relationships, list)
            or not isinstance(corrected_relationships, list)
            or (previous_relationships and not corrected_relationships)
        ):
            raise ValueError(
                "NVIDIA NIM correction changed the memory type or removed every "
                "relationship; the corrected extraction was rejected without saving."
            )

        def relationship_key(item: Any) -> tuple[str, str, str]:
            if not isinstance(item, dict):
                return ("", "", "")
            return (
                _normalise_entity(str(item.get("subject", ""))),
                normalize_relationship_predicate(str(item.get("predicate", ""))),
                _normalise_entity(str(item.get("object", ""))),
            )

        unsupported_indexes = {
            int(match.group(1))
            for issue in unsupported
            if isinstance(issue.get("path"), str)
            and (match := re.fullmatch(r"relationships\[(\d+)\]", issue["path"]))
        }
        if not unsupported_indexes:
            raise ValueError(
                "JEV rejected a relationship but did not identify its exact index; "
                "the correction was rejected without saving."
            )
        if any(
            index < 0 or index >= len(previous_relationships)
            for index in unsupported_indexes
        ):
            raise ValueError(
                "JEV returned a relationship issue path outside the extracted "
                "relationship list; the verifier result was rejected without saving."
            )

        # Preserve every relationship JEV did not reject, independent of list
        # order. Corrections may legitimately replace one rejected relation
        # with zero, one, or several candidates; the next integrity/JEV pass
        # validates every resulting relation before anything can be saved.
        supported_counts: dict[tuple[str, str, str], int] = {}
        for index, relationship in enumerate(previous_relationships):
            if index in unsupported_indexes:
                continue
            key = relationship_key(relationship)
            supported_counts[key] = supported_counts.get(key, 0) + 1

        corrected_counts: dict[tuple[str, str, str], int] = {}
        for relationship in corrected_relationships:
            key = relationship_key(relationship)
            corrected_counts[key] = corrected_counts.get(key, 0) + 1

        missing_supported = {
            key: count - corrected_counts.get(key, 0)
            for key, count in supported_counts.items()
            if corrected_counts.get(key, 0) < count
        }
        if missing_supported:
            raise ValueError(
                "NVIDIA NIM correction changed or removed a relationship that JEV "
                "had not rejected; the corrected extraction was rejected without saving."
            )

        unsupported_keys = {
            relationship_key(previous_relationships[index])
            for index in unsupported_indexes
        }
        if any(corrected_counts.get(key, 0) > 0 for key in unsupported_keys):
            raise ValueError(
                "NVIDIA NIM correction retained a relationship that JEV had rejected; "
                "the corrected extraction was rejected without saving."
            )
        if not isinstance(candidate.get("source"), dict):
            candidate["source"] = {}
        candidate["source"]["evidence"] = original_input
        candidate["source"]["speaker"] = speaker
        candidate["source"].setdefault("source_type", "conversation")

    raise RuntimeError("Unreachable integrity correction state.")


def _safe_exception_traceback(exc: Exception) -> str:
    rendered = "".join(
        traceback.format_exception(type(exc), exc, exc.__traceback__)
    )
    for secret_name in ("OPENROUTER_API_KEY", "Mem_llm_Api", "NVIDIA_API_KEY"):
        secret = os.getenv(secret_name)
        if secret:
            rendered = rendered.replace(secret, "[REDACTED]")
    return rendered

def _is_windows_console() -> bool:
    return os.name == "nt"


def _timed_input(
    prompt: str,
    *,
    timeout_seconds: float = REVIEW_ANSWER_TIMEOUT.total_seconds(),
    buffer: list[str] | None = None,
) -> str | None:
    """Read one terminal line, returning None when its deadline expires."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be greater than zero.")
    characters = buffer if buffer is not None else []
    print(prompt, end="", flush=True)
    deadline = time.monotonic() + timeout_seconds

    if _is_windows_console():
        import msvcrt

        while time.monotonic() < deadline:
            if not msvcrt.kbhit():
                time.sleep(0.05)
                continue
            character = msvcrt.getwch()
            if character in {"\x00", "\xe0"}:
                msvcrt.getwch()
                continue
            if character in {"\r", "\n"}:
                print()
                answer = "".join(characters)
                characters.clear()
                return answer
            if character == "\x03":
                raise KeyboardInterrupt
            if character == "\b":
                if characters:
                    characters.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                continue
            characters.append(character)
            sys.stdout.write(character)
            sys.stdout.flush()
        return None

    ready, _, _ = select.select([sys.stdin], [], [], timeout_seconds)
    if not ready:
        return None
    answer = sys.stdin.readline()
    if answer == "":
        return None
    return answer.rstrip("\r\n")


def _start_background_sync() -> None:
    """Start the outbox worker once for this terminal process."""
    global _background_thread

    with _background_lock:
        if _background_thread is not None and _background_thread.is_alive():
            return

        from .outbox_worker import build_worker

        worker = build_worker(_background_stop)
        _background_thread = threading.Thread(
            name="instant-memory-outbox",
            target=worker.run_forever,
            daemon=True,
        )
        _background_thread.start()


def _stop_background_sync() -> None:
    _background_stop.set()


atexit.register(_stop_background_sync)


def _normalise(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text.lower())
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _fingerprint(document: dict[str, Any]) -> str:
    timespan = document.get("timespan")
    if not isinstance(timespan, dict):
        timespan = {}
    validity = document.get("validity")
    if not isinstance(validity, dict):
        validity = {}
    entities = document.get("entities")
    if not isinstance(entities, list):
        entities = []
    relationships = document.get("relationships")
    if not isinstance(relationships, list):
        relationships = []
    canonical = {
        "memory_type_identity": canonical_type_identity(document),
        "category": _normalise(str(document.get("category", ""))),
        "content": _normalise(str(document.get("content", ""))),
        "timespan": {
            "start": _normalise(str(timespan.get("start") or "")),
            "end": _normalise(str(timespan.get("end") or "")),
        },
        "validity": {
            "valid_from": _normalise(str(validity.get("valid_from") or "")),
            "valid_until": _normalise(str(validity.get("valid_until") or "")),
            "is_current": validity.get("is_current"),
        },
        "entities": sorted(
            (
                _normalise(str(item.get("name", ""))),
                _normalise(str(item.get("type", ""))),
            )
            for item in entities
            if isinstance(item, dict)
        ),
        "relationships": sorted(
            (
                _normalise(str(item.get("subject", ""))),
                normalize_relationship_predicate(str(item.get("predicate", ""))),
                _normalise(str(item.get("object", ""))),
            )
            for item in relationships
            if isinstance(item, dict)
        ),
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _deduplication_context(document: dict[str, Any]) -> tuple[Any, ...]:
    timespan = document.get("timespan")
    if not isinstance(timespan, dict):
        timespan = {}
    validity = document.get("validity")
    if not isinstance(validity, dict):
        validity = {}
    entities = document.get("entities")
    if not isinstance(entities, list):
        entities = []
    relationships = document.get("relationships")
    if not isinstance(relationships, list):
        relationships = []
    content = str(document.get("content", ""))
    numbers = tuple(re.findall(r"\b\d+(?:[.,]\d+)*\b", content))
    negations = tuple(sorted(set(re.findall(
        r"\b(?:not|no|never|without|cannot|can't|don't|doesn't|"
        r"isn't|wasn't|won't|didn't)\b",
        content.casefold(),
    ))))
    return (
        _normalise(str(document.get("category", ""))),
        json.dumps(
            canonical_type_identity(document),
            sort_keys=True,
            separators=(",", ":"),
        ),
        _normalise(str(timespan.get("start") or "")),
        _normalise(str(timespan.get("end") or "")),
        _normalise(str(validity.get("valid_from") or "")),
        _normalise(str(validity.get("valid_until") or "")),
        validity.get("is_current"),
        tuple(sorted(
            (
                _normalise(str(item.get("name", ""))),
                _normalise(str(item.get("type", ""))),
            )
            for item in entities
            if isinstance(item, dict)
        )),
        tuple(sorted(
            (
                _normalise(str(item.get("subject", ""))),
                normalize_relationship_predicate(str(item.get("predicate", ""))),
                _normalise(str(item.get("object", ""))),
            )
            for item in relationships
            if isinstance(item, dict)
        )),
        numbers,
        negations,
    )


def deduplicate_extracted_memories(
    documents: list[Any],
    *,
    fuzzy_threshold: int = 92,
) -> list[Any]:
    """Remove only facts with exact normalized text and matching context."""
    unique: list[Any] = []
    fingerprints: set[str] = set()

    for document in documents:
        if not isinstance(document, dict):
            unique.append(document)
            continue

        content = _normalise(str(document.get("content", "")))
        if not content:
            unique.append(document)
            continue

        fingerprint = _fingerprint(document)
        if fingerprint in fingerprints:
            continue

        context = _deduplication_context(document)
        is_exact_duplicate = False
        for existing in unique:
            if not isinstance(existing, dict):
                continue
            existing_content = _normalise(str(existing.get("content", "")))
            if not existing_content or _deduplication_context(existing) != context:
                continue
            if fuzz.token_set_ratio(content, existing_content) < fuzzy_threshold:
                continue
            if (
                content == existing_content
                and _fingerprint(existing) == fingerprint
            ):
                is_exact_duplicate = True
                break
        if is_exact_duplicate:
            continue

        fingerprints.add(fingerprint)
        unique.append(document)

    return unique


def _preserve_explicit_user_usage_qualifier(
    memories: list[Any],
    user_input: str,
    *,
    speaker: str,
) -> list[Any]:
    """Keep a first-person resource-use purpose attached to the user.

    This is deliberately resource-agnostic: it handles any named tool,
    technology, database, library, framework, or resource. It prevents a
    model from splitting "I use X for Y" into "the user uses X" plus the
    unsupported general-world claim "X is used for Y".
    """
    if speaker != "user":
        return memories

    match = re.search(
        r"\b(?:i|the user)\s+(?:(?:am|currently)\s+)*(?:use|uses|used|using)\s+"
        r"(?P<resource>.+?)\s+(?P<qualifier>for|as)\s+"
        r"(?P<purpose>[^.!?;]+)",
        user_input,
        re.IGNORECASE,
    )
    if match is None:
        return memories

    resource = match.group("resource").strip(" \t,")
    raw_purpose = match.group("purpose").strip(" \t,")
    qualifier = match.group("qualifier").casefold()
    possessive_purpose = bool(
        re.match(r"^(?:my|our)\s+", raw_purpose, re.IGNORECASE)
    )
    purpose = re.sub(
        r"^(?:my|our)\s+", "", raw_purpose, flags=re.IGNORECASE
    )
    if (
        not resource or not purpose
        or re.search(r"\band\b", resource, re.IGNORECASE)
        or re.search(r"\b(?:and|but|however)\b", purpose, re.IGNORECASE)
    ):
        return memories

    purpose_phrase = f"their {purpose}" if possessive_purpose else purpose
    expected_predicate = "USES_FOR" if qualifier == "for" else "USES_AS"
    expected_content = (
        f"The user uses {resource} for {purpose_phrase}."
        if qualifier == "for"
        else f"The user uses {resource} as {purpose_phrase}."
    )

    def has_relation(memory: dict[str, Any], subject: str, predicate: str, obj: str) -> bool:
        return any(
            isinstance(relation, dict)
            and _normalise_entity(str(relation.get("subject", ""))) == _normalise_entity(subject)
            and normalize_relationship_predicate(str(relation.get("predicate", ""))) == predicate
            and _normalise_entity(str(relation.get("object", ""))) == _normalise_entity(obj)
            for relation in memory.get("relationships", [])
        )

    selected_index = None
    for index, memory in enumerate(memories):
        if not isinstance(memory, dict):
            continue
        if has_relation(memory, "User", "USES", resource):
            selected_index = index
            break

    if selected_index is None:
        # The extractor may preserve the personal content but omit its edge.
        # Match that personal memory by the explicitly named resource so the
        # purpose is not lost while the integrity engine repairs its graph.
        for index, memory in enumerate(memories):
            if (
                isinstance(memory, dict)
                and memory.get("memory_type") == "personal"
                and set(_normalise_entity(resource).split()).issubset(
                    set(_normalise_entity(str(memory.get("content", ""))).split())
                )
            ):
                selected_index = index
                break

    if selected_index is None:
        for index, memory in enumerate(memories):
            if not isinstance(memory, dict):
                continue
            if (
                has_relation(memory, resource, "USED_FOR" if qualifier == "for" else "SERVES_AS", purpose)
                and len(memory.get("relationships") or []) == 1
            ):
                selected_index = index
                break

    if selected_index is None:
        return memories

    normalized = deepcopy(memories[selected_index])
    normalized["memory_type"] = "personal"
    normalized["category"] = "Tool Usage"

    entities = normalized.get("entities")
    if not isinstance(entities, list):
        entities = []
    entity_by_name = {
        _normalise_entity(str(entity.get("name", ""))): entity
        for entity in entities if isinstance(entity, dict)
    }
    for name, entity_type in (
        ("User", "Person"),
        (resource, "Technology"),
        (purpose, "Concept"),
    ):
        key = _normalise_entity(name)
        if key not in entity_by_name:
            entity = {"name": name, "type": entity_type}
            entities.append(entity)
            entity_by_name[key] = entity
    normalized["entities"] = entities
    # Relationship endpoints must reuse the canonical entity spelling.
    resource = entity_by_name[_normalise_entity(resource)]["name"]
    purpose = entity_by_name[_normalise_entity(purpose)]["name"]
    purpose_phrase = f"their {purpose}" if possessive_purpose else purpose
    expected_content = (
        f"The user uses {resource} for {purpose_phrase}."
        if qualifier == "for"
        else f"The user uses {resource} as {purpose_phrase}."
    )
    normalized["content"] = expected_content
    normalized["summary"] = expected_content.rstrip(".")
    normalized["relationships"] = [
        {"subject": "User", "predicate": "USES", "object": resource},
        {"subject": "User", "predicate": expected_predicate, "object": purpose},
    ]

    normalized["episodic_details"] = None
    normalized["semantic_details"] = None
    normalized["procedural_details"] = None
    metadata = normalized.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    metadata["fact_key"] = None
    normalized["metadata"] = metadata

    result = []
    for index, memory in enumerate(memories):
        if index == selected_index:
            result.append(normalized)
            continue
        if not isinstance(memory, dict):
            result.append(memory)
            continue
        generalized_predicate = "USED_FOR" if qualifier == "for" else "SERVES_AS"
        if (
            memory.get("memory_type") == "semantic"
            and has_relation(memory, resource, generalized_predicate, purpose)
            and len(memory.get("relationships") or []) == 1
        ):
            continue
        result.append(memory)
    return result


def _resolve_explicit_there_context(
    memories: list[Any],
    user_input: str,
    *,
    speaker: str,
) -> list[Any]:
    """Resolve 'there' to an explicitly stated employer in the same sentence.

    This adds a contextual relationship to the personal usage memory. It does
    not create a depends_on entry: a workplace context is not a dependency.
    """
    if speaker != "user":
        return memories

    match = re.search(
        r"\b(?:i|the user)\s+(?:work|works|worked|am working|was working)\s+at\s+"
        r"(?P<context>[A-Z][\w&.' -]{1,60}?)"
        r"(?=\s+(?:and|,)\s+(?:i|the user)\b)"
        r"\s+(?:and|,)\s+(?:i|the user)\s+"
        r"(?:(?:also|currently)\s+)*(?:use|uses|used|am using)\s+"
        r"(?P<resource>[A-Z][\w.+#-]{0,50}?)\s+"
        r"(?:there|at that (?:company|organization|workplace))\b",
        user_input,
        re.IGNORECASE,
    )
    if match is None:
        return memories

    context = match.group("context").strip(" .,!?:;")
    resource = match.group("resource").strip(" .,!?:;")
    if not context or not resource:
        return memories

    selected = None
    for index, memory in enumerate(memories):
        if not isinstance(memory, dict) or memory.get("memory_type") != "personal":
            continue
        content = str(memory.get("content", ""))
        if (
            _normalise_entity(resource) in _normalise_entity(content)
            and re.search(r"\buse(?:s|d|ing)?\b", content, re.IGNORECASE)
        ):
            selected = index
            break
    if selected is None:
        return memories

    normalized = deepcopy(memories[selected])
    entities = normalized.get("entities")
    if not isinstance(entities, list):
        entities = []
    entity_by_name = {
        _normalise_entity(str(item.get("name", ""))): item
        for item in entities if isinstance(item, dict)
    }
    for name, entity_type in (("User", "Person"), (context, "Organization")):
        key = _normalise_entity(name)
        if key not in entity_by_name:
            entity = {"name": name, "type": entity_type}
            entities.append(entity)
            entity_by_name[key] = entity
    normalized["entities"] = entities
    context_name = entity_by_name[_normalise_entity(context)]["name"]

    relationships = normalized.get("relationships")
    if not isinstance(relationships, list):
        relationships = []
    contextual_edge = {
        "subject": "User",
        "predicate": "USES_AT",
        "object": context_name,
    }
    if not any(
        isinstance(edge, dict)
        and _normalise_entity(str(edge.get("subject", ""))) == "user"
        and normalize_relationship_predicate(str(edge.get("predicate", ""))) == "USES_AT"
        and _normalise_entity(str(edge.get("object", ""))) == _normalise_entity(context_name)
        for edge in relationships
    ):
        relationships.append(contextual_edge)
    normalized["relationships"] = relationships

    result = list(memories)
    result[selected] = normalized
    return result


def extract_memories(
    user_input: str,
    *,
    speaker: str = "user",
) -> list[Any]:
    """Extract structured memories using the configured NVIDIA NIM model."""
    if speaker not in {"user", "assistant", "system"}:
        raise ValueError("speaker must be user, assistant, or system.")
    speaker_context = {
        "user": (
            "The input was supplied by the user. First-person references "
            "normally refer to the user."
        ),
        "assistant": (
            "The input was supplied by the assistant/agent. First-person "
            "references refer to the assistant/agent, not the user. Preserve "
            "that actor identity in extracted memories."
        ),
        "system": (
            "The input was supplied by a system source. Preserve the actor "
            "explicitly described in the input; do not infer that it is the user."
        ),
    }[speaker]
    response = Extractor.invoke(
        [
            {
                "role": "system",
                "content": f"{MEMORY_EXTRACTION_PROMPT}\n\n{speaker_context}",
            },
            {"role": "user", "content": user_input},
        ]
    )
    # Capture provider output before parsing, cleanup, integrity repair, or deduplication.
    raw_content = getattr(response, "content", response)
    raw_text = raw_content if isinstance(raw_content, str) else json.dumps(
        raw_content, ensure_ascii=False, indent=2, default=str
    )
    logger.info(
        "RAW NVIDIA NIM EXTRACTION RESPONSE (before any post-processing):\n%s",
        raw_text,
    )
    text = str(raw_content).strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    parsed = json.loads(text)
    logger.info(
        "RAW NVIDIA NIM EXTRACTED MEMORIES (parsed JSON; before normalization, integrity, or deduplication):\n%s",
        json.dumps(parsed, ensure_ascii=False, indent=2, default=str),
    )
    # ChatOpenAI's JSON-object mode requires an object at the top level.
    # Prefer the explicit {"memories": [...]} envelope, while accepting the
    # legacy array and a single memory object for provider/model compatibility.
    if isinstance(parsed, dict) and isinstance(parsed.get("memories"), list):
        parsed = parsed["memories"]
    elif isinstance(parsed, dict) and "memory_type" in parsed:
        parsed = [parsed]
    elif not isinstance(parsed, list):
        raise ValueError(
            "Memory extractor must return a JSON array, a memories envelope, "
            "or a single memory object."
        )
    parsed = _preserve_explicit_user_usage_qualifier(
        parsed,
        user_input,
        speaker=speaker,
    )
    parsed = _resolve_explicit_there_context(
        parsed,
        user_input,
        speaker=speaker,
    )
    return deduplicate_extracted_memories(parsed)


def _review_scope_keys(review: dict[str, Any]) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    facts = [review.get("memory") or {}, review.get("existing_memory") or {}]
    for fact in facts:
        for relation in fact.get("relationships", []):
            if not isinstance(relation, dict):
                continue
            subject = _normalise_entity(str(relation.get("subject", "")))
            predicate = _dedup_predicate(str(relation.get("predicate", "")))
            if subject and predicate:
                keys.add((subject, predicate))
    return keys


def _is_relevant_review_correction(
    extracted: list[Any],
    review: dict[str, Any],
) -> list[dict[str, Any]]:
    """Keep only corrections matching the disputed relationship or category."""
    scope_keys = _review_scope_keys(review)
    if not scope_keys:
        categories = {
            _normalise(str(fact.get("category", "")))
            for fact in (
                review.get("memory") or {},
                review.get("existing_memory") or {},
            )
            if fact.get("category")
        }
        return [
            fact for fact in extracted
            if isinstance(fact, dict)
            if _normalise(str(fact.get("category", ""))) in categories
        ]

    relevant = []
    for fact in extracted:
        if not isinstance(fact, dict):
            continue
        for relation in fact.get("relationships", []):
            if not isinstance(relation, dict):
                continue
            key = (
                _normalise_entity(str(relation.get("subject", ""))),
                _dedup_predicate(str(relation.get("predicate", ""))),
            )
            if key in scope_keys:
                relevant.append(fact)
                break
    return relevant

def _save_extracted_memories(
    user_id: str,
    user_input: str,
    extracted: list[Any],
    speaker: str,
    source_reliability: float | None = None,
    *,
    quiet: bool = False,
) -> list[dict[str, Any]]:
    if not extracted:
        return []

    _start_background_sync()
    prepared: list[tuple[Any, dict[str, Any] | None, Exception | None]] = []
    for raw_memory in extracted:
        if not isinstance(raw_memory, dict):
            prepared.append((
                raw_memory,
                None,
                TypeError("Extracted memory must be a JSON object."),
            ))
            continue
        try:
            memory = deepcopy(raw_memory)

            source = memory.get("source")
            if source is None:
                source = {}
            if not isinstance(source, dict):
                raise TypeError("Extracted memory source must be an object.")
            memory["source"] = source
            source.setdefault("speaker", speaker)
            source.setdefault("timestamp", None)
            source.setdefault("source_type", "conversation")
            source["evidence"] = user_input
            # Reliability is supplied by the source integration, not inferred.
            source.pop("reliability", None)
            if source_reliability is not None:
                source["reliability"] = source_reliability

            if _is_explicit_correction(user_input):
                metadata = memory.setdefault("metadata", {})
                if isinstance(metadata, dict):
                    metadata["explicit_correction"] = True

            # Run deterministic integrity checks and JEV relationship
            # verification. NVIDIA NIM correction is permitted only for explicit
            # contradicted/insufficient JEV verdicts, never for JEV failures.
            validation_started = time.monotonic()
            logger.info(
                "Integrity validation started: memory_type=%s relationships=%d",
                memory.get("memory_type"),
                len(memory.get("relationships") or []),
            )
            with timed_stage("Integrity validation", detail=f"type={memory.get('memory_type')}"):
                integrity_result = _validate_memory_with_corrections(
                    memory,
                    user_id=user_id.strip(),
                    speaker=speaker,
                    original_input=user_input,
                )
            logger.info(
                "Integrity validation completed: memory_type=%s ms=%d",
                memory.get("memory_type"),
                int((time.monotonic() - validation_started) * 1000),
            )

            # Reject memories with blocking integrity problems.
            if integrity_result.has_blocking_issues:
                issue_details = [
                    f"{issue['code']}: {issue['message']}"
                    for issue in integrity_result.issues
                    if issue.get("severity") == "blocking"
                ]
                raise ValueError(
                    "Memory integrity validation failed: "
                    + "; ".join(issue_details)
                )

            # Continue with the inspected and repaired memory.
            memory = integrity_result.memory

            if not isinstance(memory.get("content"), str) or not memory["content"].strip():
                raise ValueError("Extracted memory content must not be empty.")

            # Perform final Pydantic and ingestion validation.
            document = MemoryFactory.to_documents(
                [memory],
                user_id.strip(),
                speaker,
            )[0]

            prepared.append((raw_memory, document, None))
        except Exception as exc:
            logger.exception(
                "Memory preparation failed for user_id=%s; stage=integrity_or_schema",
                user_id.strip(),
            )
            prepared.append((raw_memory, None, exc))

    # Claims that describe the same identified event/procedure, or explicitly
    # reference one another, form a validation dependency group. If one member
    # is invalid, do not persist only the valid-looking remainder.
    parent = list(range(len(prepared)))

    def find_group(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join_groups(left: int, right: int) -> None:
        left_root, right_root = find_group(left), find_group(right)
        if left_root != right_root:
            parent[right_root] = left_root

    dependency_owners: dict[tuple[str, str], int] = {}
    dependency_refs: list[tuple[int, tuple[str, str]]] = []
    # Shared non-actor entities connect memories extracted from the same
    # statement. For example, WORKS_AT Google and USES_AT Google belong to
    # one evidence group. Do not group on the generic User node alone.
    shared_entity_owners: dict[tuple[str, str], int] = {}
    for index, (raw_memory, document, _error) in enumerate(prepared):
        candidate = document if isinstance(document, dict) else raw_memory
        if not isinstance(candidate, dict):
            continue

        entities = candidate.get("entities")
        if isinstance(entities, list):
            for entity in entities:
                if not isinstance(entity, dict):
                    continue
                entity_name = _normalise_entity(str(entity.get("name", "")))
                entity_type = _normalise(str(entity.get("type", "")))
                if not entity_name or entity_name in {"user", "assistant", "system"}:
                    continue
                entity_key = (entity_type, entity_name)
                previous = shared_entity_owners.get(entity_key)
                if previous is None:
                    shared_entity_owners[entity_key] = index
                else:
                    join_groups(index, previous)

        for detail_field, identity_field, kind in (
            ("episodic_details", "event_id", "event"),
            ("procedural_details", "procedure_id", "procedure"),
        ):
            details = candidate.get(detail_field)
            if not isinstance(details, dict):
                continue
            identity = details.get(identity_field)
            if isinstance(identity, str) and identity.strip():
                dependency_refs.append((index, (kind, identity.strip())))
            related = details.get("related_memory_ids")
            if isinstance(related, list):
                dependency_refs.extend(
                    (index, ("memory", str(value)))
                    for value in related if value
                )
        memory_id = candidate.get("memory_id")
        if isinstance(memory_id, str) and memory_id.strip():
            dependency_owners[("memory", memory_id.strip())] = index

    for index, key in dependency_refs:
        owner = dependency_owners.get(key)
        if owner is not None:
            join_groups(index, owner)
        previous = dependency_owners.get(("dependency", key[0] + ":" + key[1]))
        if previous is not None:
            join_groups(index, previous)
        else:
            dependency_owners[("dependency", key[0] + ":" + key[1])] = index

    groups: dict[int, list[int]] = {}
    for index in range(len(prepared)):
        groups.setdefault(find_group(index), []).append(index)

    for indexes in groups.values():
        if len(indexes) < 2:
            continue
        failed_member = next(
            (prepared[index] for index in indexes if prepared[index][2] is not None),
            None,
        )
        if failed_member is None:
            continue
        failure_reason = (
            "A connected memory in this extracted batch failed validation; "
            "the dependent group was withheld to prevent a partial event/procedure."
        )
        for index in indexes:
            raw_memory, document, error = prepared[index]
            if document is not None:
                prepared[index] = (
                    raw_memory,
                    None,
                    ValueError(failure_reason),
                )

    outcomes: list[dict[str, Any]] = []

    if not quiet:
        print(f"\nExtracted {len(extracted)} memories:")
        for _, document, error in prepared:
            if document is not None:
                print(f"  - {document['content']}")
            elif error is not None:
                print("  - [invalid extracted memory]")

    for raw_memory, document, validation_error in prepared:
        if validation_error is not None:
            
            if hasattr(validation_error, "errors"):
                error_details = validation_error.errors(include_url=False)
            else:
                error_details = str(validation_error)

            logger.error(
                "Extracted memory validation failed: %s",
                error_details,
            )

            if not quiet:
                print(f"[bold red]Validation details: {error_details}[/bold red]")

            failure_traceback = _safe_exception_traceback(validation_error)
            outcomes.append({
                "status": "failed",
                "memory": raw_memory,
                "error": repr(validation_error),
                "stage": "integrity_or_schema",
                "traceback": failure_traceback,
            })

            if not quiet:
                print(f"[yellow]Raw extracted memory: {raw_memory}[/yellow]")
                print("[bold red]Full failure traceback:[/bold red]")
                print(failure_traceback)
                print(
                    "[bold red]Memory rejected; it was not sent to storage."
                    "[/bold red]"
                )
            continue
        if document is None:
            raise RuntimeError("Prepared memory has neither a document nor an error.")
        try:
            persistence_started = time.monotonic()
            logger.info(
                "Persistence/deduplication started: memory_id=%s",
                document.get("memory_id"),
            )
            with timed_stage("Deduplication and MongoDB persistence", detail=f"memory_id={document.get('memory_id')}"):
                outcome = save_memory_to_engine(document)
            logger.info(
                "Persistence/deduplication completed: memory_id=%s ms=%d",
                document.get("memory_id"),
                int((time.monotonic() - persistence_started) * 1000),
            )
            outcomes.append(outcome)
            if not quiet:
                result = outcome.get("result") or {}
                action = result.get("action", outcome["status"])
                if action == "needs_review":
                    action = "review queued"
                elif action == "keep_both":
                    action = "kept both (auto-resolved)"
                print(f"Memory: {action}")
        except Exception as exc:
            logger.error(
                "Extracted memory save failed (%s); continuing with the batch.",
                type(exc).__name__,
            )
            outcomes.append({
                "status": "failed",
                "memory": document,
                "error": repr(exc),
            })
            if not quiet:
                print(
                    "[bold red]Memory could not be saved; failure details "
                    "are available in the returned result.[/bold red]"
                )

    return outcomes


def save_memory(
    user_id: str,
    user_input: str,
    speaker: str = "user",
    *,
    source_reliability: float | None = None,
) -> list[dict[str, Any]]:
    """Extract and save memories, optionally attaching caller-trusted reliability.

    The reliability score applies to each memory extracted from this input and
    must come from the source integration, not from language-model inference.
    """
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("A valid user_id is required.")
    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("A valid user_input is required.")
    if speaker not in {"user", "assistant", "system"}:
        raise ValueError("speaker must be user, assistant, or system.")
    if source_reliability is not None:
        if isinstance(source_reliability, bool) or not isinstance(
            source_reliability, (int, float)
        ):
            raise ValueError(
                "source_reliability must be a number between 0 and 1."
            )
        try:
            source_reliability = float(source_reliability)
        except OverflowError as exc:
            raise ValueError(
                "source_reliability must be a number between 0 and 1."
            ) from exc
        if (
            not math.isfinite(source_reliability)
            or not 0.0 <= source_reliability <= 1.0
        ):
            raise ValueError("source_reliability must be a number between 0 and 1.")

    _start_background_sync()

    extraction_started = time.monotonic()
    logger.info("Extraction started: speaker=%s input_chars=%d", speaker, len(user_input))
    with timed_stage("Memory extraction", detail=f"{len(user_input)} input characters"):
        extracted = extract_memories(user_input, speaker=speaker)
    logger.info(
        "Extraction completed: memories=%d ms=%d",
        len(extracted), int((time.monotonic() - extraction_started) * 1000),
    )
    if not extracted:
        print("[yellow]No useful memories were extracted.[/yellow]")
        return []
    return _save_extracted_memories(
        user_id,
        user_input,
        extracted,
        speaker,
        source_reliability,
    )


def _prompt_due_reviews(user_id: str) -> None:
    while True:
        review = next_due_review(user_id)
        if review is None:
            return

        mark_review_prompted(user_id, review["review_id"])
        proposed = review.get("_proposed_memory") or review.get("memory") or {}
        existing = (
            review.get("_existing_memory")
            or review.get("existing_memory")
            or {}
        )
        earlier_fact = str(existing.get("content") or "").strip()
        newer_fact = str(proposed.get("content") or "").strip()
        earlier_content = earlier_fact.rstrip(".!?")
        newer_content = newer_fact.rstrip(".!?")
        print(
            "\nYou previously said: "
            f"{earlier_content}. Now you said: {newer_content}. "
            "Which is correct?"
        )
        print(f"  1. {newer_fact}")
        print(f"  2. {earlier_fact}")
        print("  3. Other (enter the correct fact)")
        print("  S. Skip")

        choice = _timed_input("Choice [1/2/3/S]: ")
        if choice is None:
            expire_pending_review(user_id, review["review_id"])
            print("That choice expired. The question is still pending.")
            return
        choice = choice.strip().casefold()
        while choice not in {"1", "2", "3", "s", "skip"}:
            choice = _timed_input("Choice [1/2/3/S]: ")
            if choice is None:
                expire_pending_review(user_id, review["review_id"])
                print("That choice expired. The question is still pending.")
                return
            choice = choice.strip().casefold()
        try:
            if choice in {"s", "skip"}:
                skip_pending_review(user_id, review["review_id"])
                return
            if choice == "1":
                target_id = review.get("target_memory_id")
                if not target_id:
                    defer_invalid_review_answer(user_id, review["review_id"])
                    return
                resolve_review(
                    user_id,
                    review["review_id"],
                    action="accept_newer",
                    target_memory_id=target_id,
                )
            elif choice == "2":
                resolve_review(
                    user_id,
                    review["review_id"],
                    action="keep_earlier",
                )
            elif choice == "3":
                corrected = _timed_input("Enter the correct fact: ")
                if corrected is None:
                    expire_pending_review(user_id, review["review_id"])
                    print("That choice expired. The question is still pending.")
                    return
                corrected = corrected.strip()
                correction_input = (
                    corrected
                    if re.match(
                        r"^\s*(?:actually|correction|i meant|to correct that)\b",
                        corrected,
                        flags=re.IGNORECASE,
                    )
                    else f"Correction: {corrected}"
                )
                corrected_facts = _is_relevant_review_correction(
                    extract_memories(correction_input),
                    review,
                )
                if not corrected_facts:
                    defer_invalid_review_answer(user_id, review["review_id"])
                    continue
                outcomes = _save_extracted_memories(
                    user_id,
                    correction_input,
                    corrected_facts,
                    "user",
                    quiet=True,
                )
                corrected_result = next(
                    (
                        item.get("result") or {}
                        for item in outcomes
                        if item.get("status") != "failed"
                        and isinstance(item.get("result"), dict)
                    ),
                    None,
                )
                if corrected_result is None:
                    print(
                        "[bold red]Correction could not be saved; "
                        "the review remains pending.[/bold red]"
                    )
                    return
                corrected_id = (
                    corrected_result.get("memory_id")
                    or corrected_result.get("target_memory_id")
                )
                review_is_pending = any(
                    item.get("review_id") == review["review_id"]
                    for item in list_reviews(user_id, limit=500)
                )
                if review_is_pending and not corrected_id:
                    print(
                        "[bold red]Correction was saved without a memory "
                        "reference; the review remains pending.[/bold red]"
                    )
                    return
                if review_is_pending:
                    resolve_review(
                        user_id,
                        review["review_id"],
                        action="neither_correct",
                        corrected_memory_id=corrected_id,
                    )
                print("[green]Saved.[/green]")
        except (EOFError, KeyboardInterrupt):
            return
        except Exception as exc:
            logger.exception("Unable to resolve review; it remains pending.")
            print("[bold red]Review action failed. Full error details:[/bold red]")
            print(_safe_exception_traceback(exc))
            print("[yellow]The review remains pending.[/yellow]")
            return


def run_terminal(user_id: str | None = None) -> None:
    """Interactive terminal loop for manually testing extraction and deduplication."""
    if user_id is None:
        user_id = input(
            "User ID (required; use a stable unique ID for this person): "
        ).strip()
    else:
        user_id = user_id.strip()

    if not user_id:
        raise SystemExit(
            "A non-empty user_id is required. Do not share one user_id "
            "between different people."
        )

    _start_background_sync()
    analyze_existing_memories(user_id)

    print("[bold green]Instant-Memory ready.[/bold green]")
    print("Type a fact or press Ctrl+C to exit.")
    print("Commands: 'quit', 'exit', or 'q'.")
    _prompt_due_reviews(user_id)

    input_buffer: list[str] = []
    while True:
        _prompt_due_reviews(user_id)
        try:
            if _is_windows_console():
                wait_seconds = seconds_until_next_review(
                    user_id,
                    maximum_seconds=3600,
                )
                user_input = _timed_input(
                    "\nYou: ",
                    timeout_seconds=max(wait_seconds, 0.1),
                    buffer=input_buffer,
                )
                if user_input is None:
                    continue
                user_input = user_input.strip()
            else:
                user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[yellow]Goodbye.[/yellow]")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("[yellow]Goodbye.[/yellow]")
            break

        try:
            save_memory(user_id=user_id, user_input=user_input)
        except Exception as exc:
            logger.exception("Terminal input processing failed.")
            print("[bold red]Input processing failed. Full error details:[/bold red]")
            print(_safe_exception_traceback(exc))
            print("[yellow]This input was not confirmed as saved. You can retry it.[/yellow]")


if __name__ == "__main__":
    run_terminal()
