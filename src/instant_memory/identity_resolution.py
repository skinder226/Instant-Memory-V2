"""Application-managed, deterministic identities for typed memories.

These IDs identify an event/procedure across separate extracted statements. They
are deliberately separate from memory_id: each observation remains its own
memory record and provenance source.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Mapping
from typing import Any


_EVENT_NOUNS = (
    "project review", "design review", "code review", "performance review",
    "meeting", "review", "appointment", "interview", "conference",
    "workshop", "presentation", "deployment", "release", "launch",
    "incident", "trip", "call", "class", "exam", "visit", "session",
)
_LEADING_NOISE = {
    "a", "an", "the", "that", "this", "at", "in", "during", "after",
    "before", "on", "my", "our", "their", "user", "i", "we",
    "attended", "attend", "joined", "join", "went", "held", "had",
    "participated", "participate", "completed", "finished", "did", "do",
    "does", "not", "never", "was", "cancelled", "canceled", "the",
    "didn", "doesn",
}
_EVENT_STOPWORDS = {
    "user", "assistant", "the", "a", "an", "at", "in", "on", "during",
    "after", "before", "that", "this", "my", "our", "their",
}


def _normalize(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text)).strip()


def _digest(prefix: str, user_id: str, anchors: Mapping[str, Any]) -> str:
    payload = "|".join(
        [user_id, *(f"{key}={_normalize(anchors[key])}" for key in sorted(anchors))]
    )
    value = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"{prefix}_{value}"


def _event_anchor(memory: Mapping[str, Any], details: Mapping[str, Any]) -> str:
    metadata = memory.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    explicit = metadata.get("event_name")
    if isinstance(explicit, str) and explicit.strip():
        return _normalize(explicit)

    text = " ".join(
        str(value or "")
        for value in (memory.get("summary"), memory.get("content"))
    ).casefold()
    for noun in sorted(_EVENT_NOUNS, key=len, reverse=True):
        match = re.search(
            r"((?:[a-z0-9][a-z0-9'-]*\\s+){0,4})" + re.escape(noun) + r"\\b",
            text,
        )
        if not match:
            continue
        words = _normalize(match.group(1) + noun).split()
        while words and words[0] in _LEADING_NOISE:
            words.pop(0)
        anchor = " ".join(words)
        if anchor:
            return anchor

    context = details.get("context")
    return _normalize(context) if isinstance(context, str) else ""


def assign_typed_identity(
    memory: dict[str, Any],
    *,
    user_id: str,
) -> dict[str, Any]:
    """Assign stable event_id/procedure_id without changing memory_id.

    Event identity is only generated when an event anchor has a date, or a
    location plus multiple participants. A lone participant is not enough:
    recurring meetings could otherwise collapse into one event.
    """
    if not isinstance(memory, dict):
        raise TypeError("memory must be a dictionary")
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("A valid user_id is required.")

    memory_type = memory.get("memory_type")
    metadata = memory.get("metadata")
    if metadata is None:
        metadata = {}
        memory["metadata"] = metadata
    if not isinstance(metadata, dict):
        raise TypeError("Memory metadata must be an object.")

    if memory_type == "episodic":
        details = memory.get("episodic_details")
        if not isinstance(details, dict):
            return memory
        existing_id = details.get("event_id")
        if isinstance(existing_id, str) and existing_id.strip():
            metadata.setdefault("identity_resolution", {
                "kind": "event",
                "status": "provided",
            })
            return memory

        anchor = _event_anchor(memory, details)
        timespan = memory.get("timespan")
        timespan = timespan if isinstance(timespan, Mapping) else {}
        location = details.get("location")
        participants = details.get("participants")
        participants = participants if isinstance(participants, list) else []
        participant_key = ",".join(sorted(
            _normalize(value) for value in participants if _normalize(value)
        ))
        date_key = "|".join(
            _normalize(timespan.get(key)) for key in ("start", "end")
        ).strip("|")
        location_key = _normalize(location)
        if anchor and (date_key or (location_key and len({_normalize(value) for value in participants if _normalize(value)}) >= 2)):
            # Prefer a date as the stable discriminator. A follow-up extraction
            # may omit participants or location even though it refers to the
            # same event; including optional fields would generate a new ID.
            if date_key:
                anchors = {"anchor": anchor, "date": date_key}
            elif location_key:
                anchors = {"anchor": anchor, "location": location_key}
            else:
                anchors = {"anchor": anchor, "participants": participant_key}
            details["event_id"] = _digest("evt", user_id.strip(), anchors)
            metadata["identity_resolution"] = {
                "kind": "event",
                "status": "generated",
                "strategy": "deterministic_anchor_v1",
                "anchor_digest": details["event_id"],
            }
        else:
            metadata["identity_resolution"] = {
                "kind": "event",
                "status": "insufficient_anchors",
                "required": "event anchor plus date, location, or participant",
            }

    elif memory_type == "procedural":
        details = memory.get("procedural_details")
        if not isinstance(details, dict):
            return memory
        existing_id = details.get("procedure_id")
        if isinstance(existing_id, str) and existing_id.strip():
            metadata.setdefault("identity_resolution", {
                "kind": "procedure",
                "status": "provided",
            })
            return memory

        name = _normalize(details.get("name"))
        purpose = _normalize(details.get("purpose"))
        if name and purpose:
            anchors = {"name": name, "purpose": purpose}
            details["procedure_id"] = _digest(
                "proc", user_id.strip(), anchors
            )
            metadata["identity_resolution"] = {
                "kind": "procedure",
                "status": "generated",
                "strategy": "deterministic_name_purpose_v1",
                "anchor_digest": details["procedure_id"],
            }
        else:
            metadata["identity_resolution"] = {
                "kind": "procedure",
                "status": "insufficient_anchors",
                "required": "procedure name and purpose",
            }

    return memory
