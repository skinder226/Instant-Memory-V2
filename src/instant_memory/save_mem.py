"""Terminal entry point and extraction pipeline for Instant-Memory.

The pipeline has two deduplication layers:
1. Extracted memories are deduplicated within the current input before MongoDB.
2. The durable engine checks each memory against the user's existing memories.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import atexit
import select
import sys
import threading
import time
from typing import Any

from dotenv import load_dotenv
from rapidfuzz import fuzz
from rich import print

from .factories.memory_factory import MemoryFactory
from .llm import Extractor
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
from .deduplication_engine import (
    REVIEW_ANSWER_TIMEOUT,
    _is_explicit_correction,
    _normalise,
    _normalise_entity,
    _dedup_predicate,
    normalize_relationship_predicate,
)

load_dotenv()

_background_stop = threading.Event()
_background_thread: threading.Thread | None = None
_background_lock = threading.Lock()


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
    canonical = {
        "category": _normalise(str(document.get("category", ""))),
        "content": _normalise(str(document.get("content", ""))),
        "relationships": sorted(
            (
                _normalise(str(item.get("subject", ""))),
                normalize_relationship_predicate(str(item.get("predicate", ""))),
                _normalise(str(item.get("object", ""))),
            )
            for item in document.get("relationships", [])
            if isinstance(item, dict)
        ),
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def deduplicate_extracted_memories(
    documents: list[dict[str, Any]],
    *,
    fuzzy_threshold: int = 92,
) -> list[dict[str, Any]]:
    """Remove exact or nearly identical memories produced for one input."""
    unique: list[dict[str, Any]] = []
    fingerprints: set[str] = set()

    for document in documents:
        if not isinstance(document, dict):
            continue

        fingerprint = _fingerprint(document)
        if fingerprint in fingerprints:
            continue

        content = _normalise(str(document.get("content", "")))
        if not content:
            continue

        if any(
            fuzz.token_set_ratio(content, _normalise(str(existing.get("content", ""))))
            >= fuzzy_threshold
            for existing in unique
        ):
            continue

        fingerprints.add(fingerprint)
        unique.append(document)

    return unique


def extract_memories(user_input: str) -> list[dict[str, Any]]:
    """Extract structured memories using the configured Groq model."""
    response = Extractor.invoke(
        [
            {"role": "system", "content": MEMORY_EXTRACTION_PROMPT},
            {"role": "user", "content": user_input},
        ]
    )
    text = str(getattr(response, "content", response)).strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError("Memory extractor must return a JSON array.")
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
    extracted: list[dict[str, Any]],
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
            if _normalise(str(fact.get("category", ""))) in categories
        ]

    relevant = []
    for fact in extracted:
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
    extracted: list[dict[str, Any]],
    speaker: str,
    source_reliability: float | None = None,
    *,
    quiet: bool = False,
) -> list[dict[str, Any]]:
    if not extracted:
        return []

    _start_background_sync()
    for document in extracted:
        for relationship in document.get("relationships", []):
            if isinstance(relationship, dict):
                relationship["predicate"] = normalize_relationship_predicate(
                    str(relationship.get("predicate", ""))
                )
        document.setdefault(
            "source",
            {
                "speaker": speaker,
                "timestamp": None,
                "source_type": "conversation",
            },
        )
        if not isinstance(document["source"], dict):
            document["source"] = {
                "speaker": speaker,
                "timestamp": None,
                "source_type": "conversation",
            }
        document["source"].setdefault("speaker", speaker)
        document["source"].setdefault("timestamp", None)
        document["source"].setdefault("source_type", "conversation")
        # Reliability is supplied by the source integration, not inferred.
        document["source"].pop("reliability", None)
        if source_reliability is not None:
            document["source"]["reliability"] = source_reliability
        if _is_explicit_correction(user_input):
            metadata = document.setdefault("metadata", {})
            if isinstance(metadata, dict):
                metadata["explicit_correction"] = True

    documents = MemoryFactory.to_documents(extracted, user_id.strip(), speaker)
    outcomes: list[dict[str, Any]] = []

    if not quiet:
        print(f"\nExtracted {len(documents)} memories:")
        for document in documents:
            print(f"  - {document['content']}")

    for document in documents:
        try:
            outcome = save_memory_to_engine(document)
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
            print(f"[bold red]Failed to save memory:[/bold red] {exc}")
            raise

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

    extracted = extract_memories(user_input)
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
                corrected_id = (
                    (outcomes[0].get("result") or {}).get("memory_id")
                    if outcomes
                    else None
                )
                if any(
                    item.get("review_id") == review["review_id"]
                    for item in list_reviews(user_id, limit=500)
                ):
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
            print(f"[bold red]Unable to resolve review:[/bold red] {exc}")
            return


def run_terminal(user_id: str | None = None) -> None:
    """Interactive terminal loop for manually testing extraction and deduplication."""
    user_id = (user_id or input("User ID [default: user_123]: ").strip()) or "user_123"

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
            print(f"[bold red]Unable to process input:[/bold red] {exc}")


if __name__ == "__main__":
    run_terminal()
