"""Evidence-driven, recovery-first memory deduplication.

MongoDB is the source of truth.  Pinecone and Neo4j are discovery/sync
adapters, never authorities for a mutation.  The adapter interfaces are
deliberately small so the engine can be tested with fakes and so optional
services can be unavailable.
"""

from __future__ import annotations
from rich import print
import hashlib
import json
import logging
import math
import os
import time
import re
import uuid
import unicodedata
import calendar
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone, timedelta
from enum import Enum
from difflib import SequenceMatcher
from typing import Any, Callable, Iterable, Mapping, Protocol

import requests
from pymongo.errors import DuplicateKeyError, OperationFailure
from instant_memory.schema import MemorySchema
from instant_memory.memory_type_utils import (
    compare_type_details,
    merge_type_details,
    canonical_type_identity,
)

logger = logging.getLogger("instant_memory.deduplication")

JEV_MIN_CONFIDENCE = 0.80
JEV_STRICT_CONFIDENCE = 0.90
REVIEW_QUEUE_COOLDOWN = timedelta(hours=1)
REVIEW_SKIP_DELAY = timedelta(hours=24)
REVIEW_ANSWER_TIMEOUT = timedelta(seconds=30)
REVIEW_USAGE_WINDOW = timedelta(days=30)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _session_kwargs(session: Any | None) -> dict[str, Any]:
    return {"session": session} if session is not None else {}


def _normalise(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    value = "".join(
        character
        for character in value
        if unicodedata.category(character)[0] != "P"
    )
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value)).strip()


def embedding_text(memory: Mapping[str, Any]) -> str:
    return f"Content: {memory.get('content', '')}\nSummary: {memory.get('summary', '')}".strip()


class JevError(RuntimeError):
    """Raised when the optional JEv adapter cannot produce a valid response."""


class OperationState(str, Enum):
    RECEIVED = "RECEIVED"
    ANALYZING = "ANALYZING"
    DECIDED = "DECIDED"
    PREPARED = "PREPARED"
    COMMITTING = "COMMITTING"
    SYNC_PENDING = "SYNC_PENDING"
    COMPLETED = "COMPLETED"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"
    RESTORED = "RESTORED"


class Operation(str, Enum):
    CREATE = "new"
    MERGE = "merge"
    UPDATE = "update"
    SUPERSEDE = "supersede"
    COEXIST = "coexist"
    KEEP_BOTH = "keep_both"
    REJECT_CANDIDATE = "reject_candidate"
    NEEDS_REVIEW = "needs_review"
    CONFLICT = "conflict"
    NO_OP = "duplicate"
    REVIEW = "review"


@dataclass(frozen=True)
class MemoryFingerprint:
    user_id: str
    revision: int
    value: str


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    user_id: str
    content: str
    summary: str
    category: str
    fingerprint: MemoryFingerprint
    revision: int = 1
    source: Mapping[str, Any] = field(default_factory=dict)
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryCandidate:
    memory: MemoryRecord
    source: str
    score: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvidenceRecord:
    candidate_id: str
    identity: float
    semantic: float
    structural: float
    temporal: float
    provenance: float
    contradiction: bool
    reasons: tuple[str, ...] = ()
    temporal_relation: str = "unknown"
    incoming_period_known: bool = False
    existing_period_known: bool = False
    content_extension: bool = False
    conflict_type: str = "none"
    explicit_correction: bool = False
    incoming_source_reliability: float | None = None
    existing_source_reliability: float | None = None
    incoming_confidence: float = 0.0
    existing_confidence: float = 0.0
    correction_scope_matches: bool = False
    mergeable_periods: bool = False
    complementary_relationships: bool = False
    memory_type_match: bool = True
    type_relation: str = "generic"


@dataclass(frozen=True)
class EvidenceEvaluation:
    incoming_id: str
    records: tuple[EvidenceRecord, ...]
    requires_escalation: bool = False


@dataclass(frozen=True)
class TemporalEvaluation:
    relation: str
    compatible: bool
    reason: str
    incoming_period_known: bool = False
    existing_period_known: bool = False
    incoming_start: date | None = None
    incoming_end: date | None = None
    existing_start: date | None = None
    existing_end: date | None = None


@dataclass(frozen=True)
class ContradictionResult:
    detected: bool
    resolvable: bool
    reason: str
    conflict_type: str = "none"


@dataclass(frozen=True)
class MutationPlan:
    operation: str
    source_memory_ids: tuple[str, ...]
    target_memory_id: str | None
    preserve_originals: bool = True


@dataclass(frozen=True)
class DeduplicationDecision:
    decision_id: str
    user_id: str
    operation: str
    source_memory_ids: tuple[str, ...]
    target_memory_id: str | None
    explanation: str
    evidence: tuple[EvidenceRecord, ...]
    confidence: float
    jev_escalated: bool
    reversible: bool
    mutation_plan: MutationPlan


@dataclass(frozen=True)
class MutationJournal:
    operation_id: str
    user_id: str
    state: str
    decision: str
    memory_ids: tuple[str, ...]
    originals: tuple[Mapping[str, Any], ...]
    created_at: datetime


@dataclass(frozen=True)
class OutboxEvent:
    event_id: str
    user_id: str
    memory_id: str
    operation_id: str
    created_at: datetime


@dataclass(frozen=True)
class RecoveryResult:
    operation_id: str
    action: str
    recovered: bool
    reason: str


@dataclass(frozen=True)
class DeduplicationResult:
    status: str
    result: Mapping[str, Any]
    search: Mapping[str, Any]
    operation_id: str


class JevAdapter(Protocol):
    def decide(self, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...


class JevClient:
    """OpenRouter Decisions API adapter for conservative memory deduplication."""

    DEFAULT_URL = "https://openrouter.ai/api/alpha/decisions"
    DEFAULT_MODEL = "typesafe/jev-1.14"
    ACTIONS = {
        Operation.NO_OP.value: "The incoming fact is already represented; do not mutate it.",
        Operation.UPDATE.value: "The same fact is better expressed by updating the selected memory.",
        Operation.SUPERSEDE.value: "A newer value replaces a single-valued current fact, such as a name.",
        Operation.MERGE.value: "Combine compatible complementary facts while preserving provenance.",
        Operation.COEXIST.value: "Both facts are compatible and should remain independently available.",
        Operation.KEEP_BOTH.value: "A conflict is unresolved; retain both facts without overwriting either.",
        Operation.REJECT_CANDIDATE.value: "Reject the incoming fact because its evidence is less reliable.",
        Operation.NEEDS_REVIEW.value: "Mark uncertainty; ask the user only when JEv cannot decide.",
        Operation.CONFLICT.value: "Facts disagree for overlapping time periods; preserve both without overwriting.",
        Operation.CREATE.value: "The incoming fact is distinct and should be stored separately.",
        Operation.REVIEW.value: "Evidence is ambiguous or insufficient for a safe automatic decision.",
    }

    TARGET_ACTIONS = {
        Operation.NO_OP.value,
        Operation.UPDATE.value,
        Operation.SUPERSEDE.value,
        Operation.MERGE.value,
        Operation.CONFLICT.value,
        Operation.REJECT_CANDIDATE.value,
    }

    def __init__(
        self,
        api_key: str,
        *,
        url: str = DEFAULT_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
        connect_timeout: float = 10.0,
        max_transport_retries: int = 1,
    ) -> None:
        if timeout <= 0 or connect_timeout <= 0:
            raise ValueError("JEv timeouts must be positive.")
        if max_transport_retries < 0:
            raise ValueError("JEv transport retries cannot be negative.")
        self.api_key, self.url, self.model = api_key, url, model
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.max_transport_retries = max_transport_retries

    def build_request(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        incoming = payload.get("incoming")
        candidates = payload.get("candidates")
        if not isinstance(incoming, Mapping) or not isinstance(candidates, list):
            raise JevError("JEv requires an incoming memory and candidate list")

        candidate_memories = []
        target_choices = {"none": "No existing memory is an appropriate target."}
        visible_fields = (
            "memory_id",
            "content",
            "summary",
            "category",
            "entities",
            "relationships",
            "timespan",
            "validity",
            "source",
            "confidence",
            "importance",
            "stability",
            "reusability",
            "metadata",
        )
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            raw_candidate = candidate.get("raw")
            source = raw_candidate if isinstance(raw_candidate, Mapping) else candidate
            memory_id = source.get("memory_id") or candidate.get("memory_id")
            if not isinstance(memory_id, str) or not memory_id:
                continue
            candidate_memories.append({
                key: source[key]
                for key in visible_fields
                if key in source
            })
            summary = source.get("summary") or source.get("content") or "No text"
            target_choices[memory_id] = (
                f"Existing memory {memory_id}: {str(summary)[:500]}"
            )
        if not candidate_memories:
            raise JevError("JEv requires at least one valid candidate memory")

        action_choices = {
            action: self.ACTIONS[action]
            for action in self.ACTIONS
        }
        request_payload = {
            "model": self.model,
            "state": {
                "task": (
                    "Compare the incoming memory with the candidate memories as "
                    "propositions, not as exact graph-edge strings. The same "
                    "proposition may be expressed with reversed subject/object "
                    "orientation or a different but semantically equivalent "
                    "predicate. Compare the meaning of the complete claims, "
                    "including entities, roles, polarity, attribution, modality "
                    "and time scope; do not require identical predicate labels "
                    "or edge direction. Shared entities alone are not proof of "
                    "identity: distinct claims about the same entity must "
                    "coexist. Treat genuinely equivalent paraphrases as already "
                    "represented, while preserving additional claims and "
                    "contradictions. When an incoming memory retains a candidate's "
                    "core proposition but adds a source-supported qualifier or "
                    "equivalent predicate articulation, prefer update/merge of "
                    "that candidate over creating another copy; create only when "
                    "no candidate represents the same complete claim. "
                    "Respect explicit time periods: non-overlapping "
                    "periods are separate facts that may coexist. Compare conflict "
                    "type, explicit corrections, source reliability, timestamps, "
                    "validity and confidence. Never overwrite on uncertain "
                    "evidence; keep both for automatic conservative resolution. "
                    "Never invent ids."
                ),
                "incoming_memory": dict(incoming),
                "candidate_memories": candidate_memories,
            },
            "questions": {
                "action": {
                    "type": "choice",
                    "instructions": (
                        "Choose the safest deduplication action for the incoming "
                        "memory after comparing it with all candidates."
                    ),
                    "criteria": action_choices,
                },
                "target_memory_id": {
                    "type": "choice",
                    "instructions": (
                        "Which candidate is the best target for the selected "
                        "action? Choose none when the action is new or no "
                        "candidate is a safe target."
                    ),
                    "criteria": target_choices,
                },
            },
        }
        return json.loads(json.dumps(request_payload, default=str))

    def decide(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        try:
            response = requests.post(
                self.url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=self.build_request(payload),
                timeout=self.timeout,
            )
            if response.status_code == 401:
                raise JevError(
                    "JEv rejected the OPENROUTER_API_KEY (HTTP 401 Unauthorized)"
                )
            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                raise JevError(
                    "OpenRouter Decisions API returned "
                    f"HTTP {response.status_code}"
                ) from exc
            body = response.json()
            answers = body.get("answers") if isinstance(body, Mapping) else None
            if not isinstance(answers, Mapping):
                raise JevError("JEv response did not contain typed answers")
            action_answer = answers.get("action")
            target_answer = answers.get("target_memory_id")
            if not isinstance(action_answer, Mapping) or not isinstance(
                target_answer, Mapping
            ):
                raise JevError("JEv response omitted a required decision")
            action = action_answer.get("choice")
            target = target_answer.get("choice")
            confidence = float(action_answer["confidence"])
            candidate_ids = {
                str(candidate.get("memory_id"))
                for candidate in payload["candidates"]
                if isinstance(candidate, Mapping) and candidate.get("memory_id")
            }
            if action not in self.ACTIONS:
                raise JevError("JEv returned an unsupported deduplication action")
            if action in self.TARGET_ACTIONS:
                if not isinstance(target, str) or target not in candidate_ids:
                    raise JevError("JEv selected a target outside the candidate set")
                confidence = min(confidence, float(target_answer["confidence"]))
            else:
                target = None
        except JevError:
            raise
        except (
            requests.RequestException,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
        ) as exc:
            raise JevError("JEv request returned invalid output") from exc
        if not 0 <= confidence <= 1:
            raise JevError("JEv confidence is outside [0, 1]")
        return {
            "action": action,
            "target_memory_id": target,
            "confidence": confidence,
            "explanation": (
                "JEv selected this action based on the incoming memory and "
                "provided candidates."
            ),
        }



    def verify_relationships(
        self,
        *,
        evidence: str,
        speaker: str,
        memory_type: str,
        relationships: list[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Ask JEV to verify each extracted relationship against source evidence.

        The original evidence is returned as a bound evidence payload. JEV's
        choice is the semantic verdict; no model-generated quotation is trusted.
        """
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise JevError("OPENROUTER_API_KEY is required for JEV verification")
        if not isinstance(evidence, str) or not evidence.strip():
            raise JevError("JEV verification requires non-empty source evidence")
        if speaker not in {"user", "assistant", "system"}:
            raise JevError("JEV verification received an invalid speaker")
        if not isinstance(relationships, list):
            raise JevError("JEV relationships must be a list")
        if not relationships:
            return []

        choices = {
            "supported": "The source evidence entails this exact relationship.",
            "contradicted": "The source evidence contradicts this relationship.",
            "insufficient": "The source evidence does not establish this relationship.",
        }
        questions: dict[str, Any] = {}
        claims: list[dict[str, Any]] = []
        for index, relationship in enumerate(relationships):
            if not isinstance(relationship, Mapping):
                raise JevError(f"JEV relationship {index} is not an object")
            subject = relationship.get("subject")
            predicate = relationship.get("predicate")
            obj = relationship.get("object")
            if not all(isinstance(value, str) and value.strip()
                       for value in (subject, predicate, obj)):
                raise JevError(f"JEV relationship {index} has invalid endpoints")
            claims.append({
                "index": index,
                "subject": subject,
                "predicate": normalize_relationship_predicate(predicate),
                "object": obj,
            })
            questions[f"relationship_{index}"] = {
                "type": "choice",
                "instructions": (
                    "Judge whether this complete subject-predicate-object claim, "
                    "including polarity, attribution, tense, modality and time "
                    "scope, is entailed by source_evidence. Do not use world "
                    "knowledge or infer a relation from entity co-occurrence."
                ),
                "criteria": choices,
            }

        request_payload = {
            "model": self.model,
            "state": {
                "task": (
                    "Evaluate the complete relationship set in the context of "
                    "the original source evidence before assigning individual "
                    "verdicts. Claims must preserve the source's polarity, "
                    "attribution, modality, tense and time scope. Check contrast, "
                    "negation, replacement and explicit correction across the "
                    "whole set: two individually plausible claims must not both "
                    "be marked supported when the source says one replaces or "
                    "excludes the other. Do not treat entity co-occurrence as a "
                    "relationship. Understand paraphrases and spelling errors, "
                    "but do not invent facts. Choose 'supported' only when the "
                    "complete subject-predicate-object claim is entailed by the "
                    "source in the context of all other claims; choose "
                    "'contradicted' only when the source conflicts with it; "
                    "otherwise choose 'insufficient'. Confidence is a separate "
                    "uncertainty score and must not change the selected "
                    "categorical verdict."
                ),
                "speaker": speaker,
                "speaker_resolution": (
                    "Resolve first-person references in source_evidence to the "
                    "speaker's canonical entity: user -> User, assistant -> "
                    "Assistant, system -> System. Resolve second-person references "
                    "only when the source explicitly addresses that speaker. "
                    "This is an attribution rule, not permission to infer other "
                    "relationships."
                ),
                "memory_type": memory_type,
                "source_evidence": evidence,
                "claims": claims,
            },
            "questions": questions,
        }
        try:
            response = None
            for attempt in range(self.max_transport_retries + 1):
                try:
                    response = requests.post(
                        self.url,
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json",
                        },
                        json=request_payload,
                        # Separate connection establishment from response
                        # reading. A stalled TLS handshake must not consume the
                        # full model-response timeout.
                        timeout=(self.connect_timeout, self.timeout),
                    )
                    break
                except (requests.Timeout, requests.ConnectionError):
                    if attempt >= self.max_transport_retries:
                        raise
                    logger.warning(
                        "JEv transport attempt %d/%d failed; retrying once "
                        "(connect_timeout=%.1fs read_timeout=%.1fs).",
                        attempt + 1,
                        self.max_transport_retries + 1,
                        self.connect_timeout,
                        self.timeout,
                    )
                    time.sleep(min(0.5 * (attempt + 1), 1.0))
            if response is None:
                raise JevError("JEv request did not produce an HTTP response.")
            if response.status_code == 401:
                raise JevError(
                    "JEv rejected OPENROUTER_API_KEY (HTTP 401 Unauthorized)"
                )
            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                raise JevError(
                    f"OpenRouter Decisions API returned HTTP {response.status_code}"
                ) from exc
            body = response.json()
            answers = body.get("answers") if isinstance(body, Mapping) else None
            if not isinstance(answers, Mapping):
                raise JevError("JEv response did not contain typed answers")
            expected_keys = set(questions)
            if set(answers) != expected_keys:
                raise JevError(
                    "JEv response did not contain exactly one answer per relationship"
                )

            results: list[dict[str, Any]] = []
            for index in range(len(relationships)):
                answer = answers.get(f"relationship_{index}")
                if not isinstance(answer, Mapping):
                    raise JevError(f"JEv answer for relationship {index} is malformed")
                choice = answer.get("choice")
                confidence_value = answer.get("confidence")
                if choice not in choices:
                    raise JevError(
                        f"JEv returned an unsupported verdict for relationship {index}"
                    )
                if isinstance(confidence_value, bool):
                    raise JevError("JEv returned a non-numeric confidence")
                try:
                    confidence = float(confidence_value)
                except (TypeError, ValueError) as exc:
                    raise JevError("JEv returned a missing or invalid confidence") from exc
                if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                    raise JevError("JEv confidence is outside [0, 1]")
                # Relationship verification uses JEV's categorical
                # entailment verdict. JEV_MIN_CONFIDENCE is a deduplication
                # decision threshold, not a relationship-verdict threshold.
                # Keep confidence as separate metadata so a low score does not
                # rewrite "supported" or "contradicted" into "insufficient".
                verdict = choice
                results.append({
                    "index": index,
                    "verdict": verdict,
                    "confidence": confidence,
                    "reason": (
                        f"JEv classified the relationship as {choice} "
                        f"with confidence {confidence:.3f}."
                    ),
                    # This is the exact source payload supplied to JEV, not a
                    # model-generated quotation. The integrity engine checks
                    # that this value is unchanged before accepting the verdict.
                    "evidence": evidence,
                })
            return results
        except JevError:
            raise
        except (
            requests.RequestException,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
        ) as exc:
            raise JevError(
                f"JEV relationship verification failed: {type(exc).__name__}: {exc}"
            ) from exc


def _fingerprint(memory: MemorySchema, revision: int = 1) -> MemoryFingerprint:
    canonical = {
        "memory_type_identity": canonical_type_identity(
            memory.model_dump(mode="python")
        ),
        "category": _normalise(memory.category),
        "content": _normalise(memory.content),
        "timespan": {
            "start": _normalise(memory.timespan.start or ""),
            "end": _normalise(memory.timespan.end or ""),
        },
        "relationships": sorted(
            (
                _normalise(r.subject),
                _dedup_predicate(r.predicate),
                _normalise(r.object),
            )
            for r in memory.relationships
        ),
        "user_id": memory.user_id,
    }
    value = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return MemoryFingerprint(memory.user_id, revision, value)


def _record(document: Mapping[str, Any]) -> MemoryRecord:
    schema_fields = set(MemorySchema.model_fields)
    memory = MemorySchema.model_validate(
        {key: value for key, value in document.items() if key in schema_fields}
    )
    revision = int(document.get("revision", 1))
    return MemoryRecord(
        memory_id=memory.memory_id,
        user_id=memory.user_id,
        content=memory.content,
        summary=memory.summary,
        category=memory.category,
        source=document.get("source", {}),
        fingerprint=_fingerprint(memory, revision),
        revision=revision,
        raw=dict(document),
    )


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9][a-z0-9_-]+", _normalise(text)) if len(token) > 2}


_CONTENT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "i", "in", "is", "it", "me", "my", "of", "on", "or", "the",
    "their", "this", "to", "user", "was", "were", "with",
}


def _meaningful_content_tokens(text: str) -> set[str]:
    return _tokens(text) - _CONTENT_STOPWORDS


def _is_explicit_correction(text: str) -> bool:
    return bool(re.search(
        r"\b(?:sorry|actually|correction|i meant|i was wrong|i was mistaken|that was wrong|"
        r"to correct that|instead|not .{1,80} but)\b",
        text,
        flags=re.IGNORECASE,
    ))


def _is_current_assertion(text: str) -> bool:
    return bool(re.search(
        r"\b(?:current(?:ly)?|right now|at present|as of now)\b",
        text,
        flags=re.IGNORECASE,
    ))


_SINGLE_VALUE_PREDICATES = {
    "HAS_NAME",
    "HAS_BIRTHDATE",
    "HAS_PRONOUNS",
    "HAS_TITLE",
    "HAS_ROLE",
    "LIVES_IN",
    "HAS_ADDRESS",
    "HAS_AGE"
}
# Cardinality is not inferred from a closed predicate vocabulary. Unknown
# predicates are escalated to JEV before a conflict is resolved.


def _opposite_predicate(predicate: str) -> str:
    """Return the opposite-polarity form without a closed predicate catalogue.

    NOT_ is the canonical negation marker. Legacy extractor spellings are
    normalized separately so existing records remain comparable.
    """
    value = normalize_relationship_predicate(predicate)
    if value.startswith("NOT_"):
        return value[4:]
    return f"NOT_{value}"


def normalize_relationship_predicate(predicate: str) -> str:
    """Map extraction wording to a stable, uppercase relationship name."""
    value = unicodedata.normalize("NFKC", predicate).casefold()
    value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    aliases = {
        "works_at": "WORKS_AT",
        "worked_at": "WORKS_AT",
        "work_at": "WORKS_AT",
        "is_employed_at": "WORKS_AT",
        "employed_at": "WORKS_AT",
        "employee_at": "WORKS_AT",
        "employment_at": "WORKS_AT",
        "currently_employed_at": "WORKS_AT",
        "member_of": "MEMBER_OF",
        "memberof": "MEMBER_OF",
        "team_member_of": "MEMBER_OF",
        "member_of_team": "MEMBER_OF",
        "team_membership": "MEMBER_OF",
        "part_of": "MEMBER_OF",
        "works_for": "WORKS_AT",
        "employed_by": "WORKS_AT",
        "team_member_at": "MEMBER_OF",
        "member_at": "MEMBER_OF",
        "belongs_to_team": "MEMBER_OF",
        "has_name": "HAS_NAME",
        "is_named": "HAS_NAME",
        "name_is": "HAS_NAME",
        "named": "HAS_NAME",
        "named_as": "HAS_NAME",
        "called": "HAS_NAME",
        "is_called": "HAS_NAME",
        "lives_at": "LIVES_IN",
        "live_at": "LIVES_IN",
        "lives_in": "LIVES_IN",
        "has_age": "HAS_AGE",
        "located_at": "LOCATED_IN",
        "is_studying": "LEARNING",
        "studying": "LEARNING",
        "currently_studying": "LEARNING",
        "currently_learning": "LEARNING",
        "finished_learning": "LEARNING_COMPLETED",
        "completed_learning": "LEARNING_COMPLETED",
        "finished_studying": "LEARNING_COMPLETED",
        "completed_studying": "LEARNING_COMPLETED",
        "no_longer_works_at": "ENDED_WORKING_AT",
        "ended_working_at": "ENDED_WORKING_AT",
        # Legacy negation spellings are normalized to the open NOT_ form.
        "does_not_use": "NOT_USES",
        "does_not_like": "NOT_LIKES",
        "does_not_work_at": "NOT_WORKS_AT",
        "does_not_live_in": "NOT_LIVES_IN",
        "did_not_attend": "NOT_ATTENDED",
        "does_not_participate_in": "NOT_PARTICIPATED_IN",
        "did_not_participate_in": "NOT_PARTICIPATED_IN",
    }
    return aliases.get(value, value.upper())


def _normalise_entity(value: str) -> str:
    normalized = _normalise(value)
    tokens = _tokens(value)
    # Numeric values are meaningful relationship objects (e.g. ages, counts,
    # versions). The general text tokenizer intentionally drops short tokens,
    # so preserve numeric tokens explicitly for entity/relationship matching.
    tokens.update(re.findall(r"\b\d+(?:\.\d+)?\b", normalized))
    generic = {"the", "team", "of", "company", "organization", "organisation"}
    return " ".join(token for token in sorted(tokens) if token not in generic)




def _normalise_relationship_object(predicate: str, value: str) -> str:
    """Canonicalise typed relationship values without changing entity names."""
    normalized_predicate = normalize_relationship_predicate(predicate)
    normalized_value = _normalise(value)
    if normalized_predicate == "HAS_AGE":
        match = re.fullmatch(
            r"(\d+(?:\.\d+)?)\s*(?:(?:years?|yrs?)(?:\s+old)?|y/o)?",
            normalized_value,
        )
        if match:
            return match.group(1)
    return _normalise_entity(value)


def _dedup_predicate(predicate: str) -> str:
    """Return a stable semantic predicate for identity and conflict checks."""
    value = normalize_relationship_predicate(predicate)
    aliases = {
        # Equivalent descriptions of the same learning activity.
        "IS_STUDYING": "LEARNING",
        "STUDYING": "LEARNING",
        "CURRENTLY_LEARNING": "LEARNING",
        # Completion is a lifecycle state, not a different subject fact.
        "FINISHED_LEARNING": "LEARNING_COMPLETED",
        "COMPLETED_LEARNING": "LEARNING_COMPLETED",
        "HAS_FINISHED_LEARNING": "LEARNING_COMPLETED",
        # Employment articulations share one semantic identity.
        "WORKS_AT": "employment",
        "MEMBER_OF": "employment",
        "ENDED_WORKING_AT": "employment_ended",
    }
    return aliases.get(value, value)


def _relationship_objects_equivalent(
    predicate: str,
    left: str,
    right: str,
) -> bool:
    """Compare relationship objects conservatively."""

    left_value = _normalise_relationship_object(predicate, left)
    right_value = _normalise_relationship_object(predicate, right)

    if not left_value or not right_value:
        return False

    if left_value == right_value:
        return True

    # Employment aliases can describe the same organization despite
    # a minor extraction spelling error.
    if predicate == "employment":
        return (
            SequenceMatcher(
                None,
                left_value,
                right_value,
            ).ratio() >= 0.92
        )

    return False



def _month_end(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def _shift_months(value: date, months: int) -> date:
    month_index = value.year * 12 + value.month - 1 + months
    year, month_index = divmod(month_index, 12)
    month = month_index + 1
    if not 1 <= year <= 9999:
        raise ValueError("Date offset is outside the supported range.")
    return date(
        year,
        month,
        min(value.day, calendar.monthrange(year, month)[1]),
    )


def _parse_temporal_bound(
    value: Any,
    *,
    is_end: bool,
    reference_date: date | None = None,
) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        return None

    text = re.sub(r"\s+", " ", value.strip()).strip(" ,")
    if re.fullmatch(r"\d{4}", text):
        try:
            year = int(text)
            return date(year, 12, 31) if is_end else date(year, 1, 1)
        except ValueError:
            return None
    if re.fullmatch(r"\d{4}-\d{2}", text):
        try:
            year, month = (int(part) for part in text.split("-"))
            return _month_end(year, month) if is_end else date(year, month, 1)
        except ValueError:
            return None

    month_names = "|".join(calendar.month_name[1:] + calendar.month_abbr[1:])
    month_first = re.fullmatch(
        rf"({month_names})\s+(\d{{4}})", text, flags=re.IGNORECASE
    )
    day_first = re.fullmatch(
        rf"(\d{{1,2}})\s+({month_names})[,]?\s+(\d{{4}})",
        text,
        flags=re.IGNORECASE,
    )
    month_day = re.fullmatch(
        rf"({month_names})\s+(\d{{1,2}})[,]?\s+(\d{{4}})",
        text,
        flags=re.IGNORECASE,
    )
    quarter = re.fullmatch(r"Q([1-4])\s+(\d{4})", text, flags=re.IGNORECASE)
    if quarter:
        q, year = (int(part) for part in quarter.groups())
        month = (q - 1) * 3 + 1
        try:
            return _month_end(year, month + 2) if is_end else date(year, month, 1)
        except ValueError:
            return None

    if month_first or day_first or month_day:
        try:
            if month_first:
                month_text, year_text = month_first.groups()
                month = next(
                    index for index in range(1, 13)
                    if month_text.casefold() in {
                        calendar.month_name[index].casefold(),
                        calendar.month_abbr[index].casefold(),
                    }
                )
                year = int(year_text)
                return _month_end(year, month) if is_end else date(year, month, 1)
            if day_first:
                day_text, month_text, year_text = day_first.groups()
            else:
                month_text, day_text, year_text = month_day.groups()
            month = next(
                index for index in range(1, 13)
                if month_text.casefold() in {
                    calendar.month_name[index].casefold(),
                    calendar.month_abbr[index].casefold(),
                }
            )
            return date(int(year_text), month, int(day_text))
        except (StopIteration, ValueError):
            return None

    if reference_date is not None:
        relative = text.casefold()
        if relative in {"current", "currently", "now", "present", "ongoing"}:
            return reference_date
        if relative in {"today", "yesterday", "tomorrow"}:
            offset = {"yesterday": -1, "today": 0, "tomorrow": 1}[relative]
            return reference_date + timedelta(days=offset)
        if relative in {"this year", "last year", "next year"}:
            offset = {"last year": -1, "this year": 0, "next year": 1}[relative]
            year = reference_date.year + offset
            return date(year, 12, 31) if is_end else date(year, 1, 1)
        if relative in {"this week", "last week", "next week"}:
            offset = {"last week": -1, "this week": 0, "next week": 1}[relative]
            monday = reference_date - timedelta(days=reference_date.weekday())
            start = monday + timedelta(weeks=offset)
            return start + timedelta(days=6) if is_end else start
        if relative in {"this month", "last month", "next month"}:
            offset = {"last month": -1, "this month": 0, "next month": 1}[relative]
            month_index = reference_date.year * 12 + reference_date.month - 1 + offset
            year, month_index = divmod(month_index, 12)
            month = month_index + 1
            return _month_end(year, month) if is_end else date(year, month, 1)
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None


def _period(
    timespan: Mapping[str, Any],
    *,
    reference_date: date | None = None,
) -> tuple[date, date] | None:
    start_value = timespan.get("start")
    end_value = timespan.get("end")
    range_value = (
        start_value if isinstance(start_value, str) and end_value is None else None
    )
    if isinstance(range_value, str):
        text = range_value.strip()
        duration_match = re.fullmatch(
            r"(?:for\s+)?(?:the\s+)?"
            r"(last|past|previous|prior|next|coming|upcoming)\s+"
            r"(\d+)\s+(days?|weeks?|months?|years?)",
            text,
            flags=re.IGNORECASE,
        )
        if duration_match and reference_date is not None:
            direction, amount_text, unit = duration_match.groups()
            amount = int(amount_text)
            unit = unit.casefold().rstrip("s")
            try:
                if unit == "day":
                    offset = timedelta(days=amount)
                    start = reference_date - offset
                    end = reference_date
                elif unit == "week":
                    offset = timedelta(weeks=amount)
                    start = reference_date - offset
                    end = reference_date
                elif unit == "month":
                    offset_months = amount
                    if direction.casefold() in {"next", "coming", "upcoming"}:
                        start = reference_date
                        end = _shift_months(reference_date, offset_months)
                    else:
                        start = _shift_months(reference_date, -offset_months)
                        end = reference_date
                else:
                    offset_months = amount * 12
                    if direction.casefold() in {"next", "coming", "upcoming"}:
                        start = reference_date
                        end = _shift_months(reference_date, offset_months)
                    else:
                        start = _shift_months(reference_date, -offset_months)
                        end = reference_date
            except (OverflowError, ValueError):
                return None
            return start, end
        range_match = re.fullmatch(
            r"between\s+(.+?)\s+and\s+(.+?)",
            text,
            flags=re.IGNORECASE,
        )
        if range_match is None:
            range_match = re.fullmatch(
                r"(?:from\s+)?(.+?)\s+(?:to|through|until|and)\s+(.+?)",
                text,
                flags=re.IGNORECASE,
            )
        if range_match is None:
            range_match = re.fullmatch(
                r"\s*(\d{4})\s*[-–—]\s*(\d{4})\s*", range_value
            )
        if range_match is None:
            range_match = re.fullmatch(
                r"(.+?)\s+[-–—]\s+(.+?)", text
            )
        if range_match:
            start_value, end_value = range_match.groups()
        else:
            start_only = re.fullmatch(
                r"(?:since|from)\s+(.+)", text, flags=re.IGNORECASE
            )
            end_only = re.fullmatch(
                r"(?:until|through|up to)\s+(.+)",
                text,
                flags=re.IGNORECASE,
            )
            if start_only:
                start_value, end_value = start_only.group(1), None
            elif end_only:
                start_value, end_value = None, end_only.group(1)
    start = _parse_temporal_bound(
        start_value, is_end=False, reference_date=reference_date
    )
    end = _parse_temporal_bound(
        end_value, is_end=True, reference_date=reference_date
    )
    if start is None and end is None:
        return None
    if start is None:
        start = date.min
    if end is None:
        end = date.max
    if start is None or end is None or start > end:
        return None
    return start, end


def _merge_period_bounds(
    existing_span: Mapping[str, Any],
    incoming_span: Mapping[str, Any],
    temporal: TemporalEvaluation,
) -> dict[str, str | None]:
    existing_period = (
        temporal.existing_start,
        temporal.existing_end,
    )
    incoming_period = (
        temporal.incoming_start,
        temporal.incoming_end,
    )
    if any(value is None for value in (*existing_period, *incoming_period)):
        return {
            "start": incoming_span.get("start") or existing_span.get("start"),
            "end": incoming_span.get("end") or existing_span.get("end"),
        }

    existing_start, existing_end = existing_period
    incoming_start, incoming_end = incoming_period
    if existing_start <= incoming_start:
        start, source_span = existing_start, existing_span
    else:
        start, source_span = incoming_start, incoming_span
    merged_start = (
        None
        if start == date.min
        else source_span.get("start") or start.isoformat()
    )

    if existing_end == date.max or incoming_end == date.max:
        merged_end = None
    elif existing_end >= incoming_end:
        merged_end = existing_span.get("end") or existing_end.isoformat()
    else:
        merged_end = incoming_span.get("end") or incoming_end.isoformat()

    return {"start": merged_start, "end": merged_end}


def _rewrite_period_text(
    text: str,
    previous_span: Mapping[str, Any],
    merged_span: Mapping[str, Any],
) -> str:
    old_start = previous_span.get("start")
    old_end = previous_span.get("end")
    new_start = merged_span.get("start")
    new_end = merged_span.get("end")
    if not all(isinstance(value, str) and value for value in (
        old_start, old_end, new_start, new_end
    )):
        return text

    start = re.escape(old_start)
    end = re.escape(old_end)
    replacement = f"from {new_start} to {new_end}"
    patterns = (
        rf"\bfrom\s+{start}\s+(?:to|through|until)\s+{end}\b",
        rf"\bbetween\s+{start}\s+and\s+{end}\b",
        rf"(?<!\w){start}\s*[-–—]\s*{end}(?!\w)",
    )
    for pattern in patterns:
        updated, count = re.subn(
            pattern,
            replacement,
            text,
            count=1,
            flags=re.IGNORECASE,
        )
        if count:
            return updated
    return text


def _period_text_skeleton(text: str, timespan: Mapping[str, Any]) -> str:
    start = timespan.get("start")
    end = timespan.get("end")
    if not isinstance(start, str) or not isinstance(end, str):
        return _normalise(text)
    start_pattern = re.escape(start)
    end_pattern = re.escape(end)
    patterns = (
        rf"\bfrom\s+{start_pattern}\s+(?:to|through|until)\s+{end_pattern}\b",
        rf"\bbetween\s+{start_pattern}\s+and\s+{end_pattern}\b",
        rf"(?<!\w){start_pattern}\s*[-–—]\s*{end_pattern}(?!\w)",
    )
    for pattern in patterns:
        updated, count = re.subn(
            pattern,
            "<period>",
            text,
            count=1,
            flags=re.IGNORECASE,
        )
        if count:
            return _normalise(updated)
    return _normalise(text)


def _merge_unique_sentences(existing: str, incoming: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", f"{existing.strip()} {incoming.strip()}")
    unique: list[str] = []
    seen: set[str] = set()
    for sentence in sentences:
        sentence = sentence.strip()
        key = _normalise(sentence)
        if sentence and key not in seen:
            seen.add(key)
            unique.append(sentence)
    return " ".join(unique)


def _explicit_timespan(text: str) -> dict[str, str | None] | None:
    year = r"(?:19|20)\d{2}"
    months = "|".join(
        re.escape(value)
        for value in (*calendar.month_name[1:], *calendar.month_abbr[1:])
    )
    date_bound = (
        rf"(?:"
        rf"{year}(?:-\d{{2}}(?:-\d{{2}})?)?"
        rf"|Q[1-4]\s+{year}"
        rf"|(?:{months})\s+\d{{1,2}}[,]?\s+{year}"
        rf"|\d{{1,2}}\s+(?:{months})[,]?\s+{year}"
        rf"|(?:{months})\s+{year}"
        rf")"
    )
    range_patterns = (
        rf"\bbetween\s+(?P<start>{date_bound})\s+and\s+"
        rf"(?P<end>{date_bound})\b",
        rf"\bfrom\s+(?P<start>{date_bound})\s+"
        rf"(?:to|through|until|[-–—])\s+(?P<end>{date_bound})\b",
        rf"\b(?P<start>{date_bound})\s+(?:to|through|until)\s+"
        rf"(?P<end>{date_bound})\b",
        rf"\b(?P<start>{date_bound})\s*[-–—]\s*"
        rf"(?P<end>{date_bound})\b",
    )
    for pattern in range_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            timespan = {
                "start": match.group("start"),
                "end": match.group("end"),
            }
            if (
                _parse_temporal_bound(timespan["start"], is_end=False) is not None
                and _parse_temporal_bound(timespan["end"], is_end=True) is not None
            ):
                return timespan

    for pattern, key in (
        (rf"\b(?:since|from)\s+(?P<bound>{date_bound})\b", "start"),
        (rf"\b(?:until|through|up to)\s+(?P<bound>{date_bound})\b", "end"),
    ):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            bound = match.group("bound")
            if _parse_temporal_bound(bound, is_end=key == "end") is not None:
                return {"start": bound if key == "start" else None,
                        "end": bound if key == "end" else None}

    match = re.search(
        rf"\b(?:in|during|on)\s+(?P<bound>{date_bound})\b",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        bound = match.group("bound")
        if (
            _parse_temporal_bound(bound, is_end=False) is not None
            and _parse_temporal_bound(bound, is_end=True) is not None
        ):
            return {"start": bound, "end": bound}
    return None


def _metadata_terms(metadata: Mapping[str, Any]) -> set[str]:
    terms: set[str] = set()
    for key in ("aliases", "tags", "topics", "deduplication_keys"):
        values = metadata.get(key, [])
        if isinstance(values, str):
            values = [values]
        if isinstance(values, (list, tuple, set)):
            terms.update(
                _metadata_normalise(value)
                for value in values
                if isinstance(value, str)
            )
    return {term for term in terms if term}


def _metadata_normalise(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value)).strip()


_ASSERTION_WRAPPER_PREDICATES = {
    "STATE", "STATES", "SAY", "SAYS", "MENTION", "MENTIONS",
    "REPORT", "REPORTS", "CLAIM", "CLAIMS", "ASSERT", "ASSERTS",
    "TELL", "TELLS", "EXPRESS", "EXPRESSES",
}


def _metadata_fact_key(metadata: Mapping[str, Any]) -> str:
    value = metadata.get("fact_key")
    if not isinstance(value, str):
        return ""
    normalized = _metadata_normalise(value)
    # Speech-act labels describe that a sentence was uttered, not the fact
    # expressed by that sentence. They must never be candidate identity keys.
    predicate = normalized.split()[-1].upper() if normalized else ""
    if predicate in _ASSERTION_WRAPPER_PREDICATES:
        return ""
    return normalized


def _canonicalize_dedup_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(metadata)
    if isinstance(result.get("fact_key"), str):
        result["fact_key"] = _metadata_fact_key(result)
    for key in ("aliases", "tags", "topics", "deduplication_keys"):
        values = result.get(key)
        if isinstance(values, str):
            values = [values]
        if isinstance(values, (list, tuple, set)):
            result[key] = sorted({
                _metadata_normalise(value)
                for value in values
                if isinstance(value, str) and _metadata_normalise(value)
            })
    return result


class DeduplicationEngine:
    """Coordinates candidate discovery, conservative decisions and durable writes."""

    _transitions = {
        OperationState.RECEIVED: {
            OperationState.ANALYZING,
            OperationState.RECOVERY_REQUIRED,
            OperationState.RESTORED,
        },
        OperationState.ANALYZING: {
            OperationState.DECIDED,
            OperationState.RECOVERY_REQUIRED,
            OperationState.RESTORED,
        },
        OperationState.DECIDED: {
            OperationState.PREPARED,
            OperationState.COMPLETED,
            OperationState.RECOVERY_REQUIRED,
            OperationState.RESTORED,
        },
        OperationState.PREPARED: {
            OperationState.COMMITTING,
            OperationState.COMPLETED,
            OperationState.RECOVERY_REQUIRED,
            OperationState.RESTORED,
        },
        OperationState.COMMITTING: {
            OperationState.SYNC_PENDING,
            OperationState.RECOVERY_REQUIRED,
            OperationState.RESTORED,
        },
        OperationState.SYNC_PENDING: {
            OperationState.COMPLETED,
            OperationState.RECOVERY_REQUIRED,
            OperationState.RESTORED,
        },
        OperationState.COMPLETED: {OperationState.RESTORED},
        OperationState.RECOVERY_REQUIRED: {
            OperationState.RESTORED,
            OperationState.COMMITTING,
            OperationState.SYNC_PENDING,
        },
        OperationState.RESTORED: set(),
    }

    def __init__(
        self,
        mongo: Any,
        *,
        pinecone_index: Any = None,
        neo4j_driver: Any = None,
        embedding_function: Callable[[str], list[float]] | None = None,
        jev: JevAdapter | None = None,
        candidate_limit: int = 8,
        min_confidence: float = JEV_MIN_CONFIDENCE,
        strict_confidence: float = JEV_STRICT_CONFIDENCE,
        vector_min_score: float = 0.0,
        pinecone_query_timeout_seconds: float = 15.0,
        neo4j_query_timeout_seconds: float = 15.0,
    ) -> None:
        if pinecone_query_timeout_seconds <= 0 or neo4j_query_timeout_seconds <= 0:
            raise ValueError("Candidate-search timeouts must be positive.")
        self.pinecone_query_timeout_seconds = pinecone_query_timeout_seconds
        self.neo4j_query_timeout_seconds = neo4j_query_timeout_seconds
        self.database = mongo
        self.memories = mongo["memories"]
        self.journals = mongo["mutation_journals"]
        self.operations = mongo["operations"]
        self.outbox = mongo["outbox"]
        self.reviews = mongo["deduplication_reviews"]
        self.review_schedule = mongo["deduplication_review_schedule"]
        self.memory_usage_events = mongo["memory_usage_events"]
        self.pinecone = pinecone_index
        self.neo4j = neo4j_driver
        self.embedding_function = embedding_function
        self.jev = jev
        self.candidate_limit = max(1, candidate_limit)
        self.min_confidence = min_confidence
        self.strict_confidence = strict_confidence
        self.vector_min_score = vector_min_score
        self.use_transactions = self._detect_transaction_support(mongo)
        self.sync_targets = {"pinecone": pinecone_index is not None, "neo4j": neo4j_driver is not None}
        self._jev_disabled = False
        self._ensure_indexes()

    @staticmethod
    def _detect_transaction_support(database: Any) -> bool:
        client = getattr(database, "client", None)
        if client is None or not callable(getattr(client, "start_session", None)):
            return False
        hello = client.admin.command("hello")
        return bool(
            hello.get("setName")
            or hello.get("msg") == "isdbgrid"
            or hello.get("serviceId")
        )

    def _run_transaction(self, callback: Callable[[Any | None], Any]) -> Any:
        if not getattr(self, "use_transactions", False):
            return callback(None)

        client = self.database.client
        try:
            with client.start_session() as session:
                return session.with_transaction(callback)
        except OperationFailure as exc:
            unsupported = (
                "Transaction numbers are only allowed" in str(exc)
                or "transactions are not supported" in str(exc).casefold()
            )
            if not unsupported:
                raise
            self.use_transactions = False
            logger.warning(
                "MongoDB transactions are unavailable; using journal-based "
                "recovery for subsequent mutations."
            )
            return callback(None)

    def _ensure_indexes(self) -> None:
        for collection, keys in (
            (self.memories, [("user_id", 1), ("memory_id", 1)]),
            (self.memories, [("user_id", 1), ("fingerprint", 1)]),
            (self.memories, [("user_id", 1), ("relationships.subject", 1), ("relationships.predicate", 1)]),
            (self.memories, [("user_id", 1), ("metadata.fact_key", 1)]),
            (self.memories, [("user_id", 1), ("metadata.tags", 1)]),
            (self.operations, [("user_id", 1), ("idempotency_key", 1)]),
            (self.outbox, [("user_id", 1), ("memory_id", 1)]),
            (
                self.review_schedule,
                [("user_id", 1)],
            ),
            (
                self.reviews,
                [("user_id", 1), ("status", 1), ("next_prompt_at", 1)],
            ),
            (
                self.reviews,
                [("user_id", 1), ("status", 1), ("target_memory_id", 1)],
            ),
            (
                self.reviews,
                [("review_id", 1)],
            ),
            (
                self.memory_usage_events,
                [("user_id", 1), ("memory_id", 1), ("occurred_at", 1)],
            ),
            (
                self.memory_usage_events,
                [("event_id", 1)],
            ),
        ):
            if collection is self.operations:
                operation_index_keys = tuple(keys)
                partial_filter = {"idempotency_key": {"$type": "string"}}
                existing_indexes = collection.index_information()
                for name, details in existing_indexes.items():
                    existing_key = details.get("key", [])

                    try:
                        existing_index_keys = tuple(
                            (field, direction)
                            for field, direction in existing_key
                        )
                    except (TypeError, ValueError):
                        continue

                    if existing_index_keys != operation_index_keys:
                        continue
                    if (
                        details.get("unique") is True
                        and details.get("partialFilterExpression") == partial_filter
                    ):
                        break
                    duplicate = next(iter(collection.aggregate([
                        {
                            "$match": {
                                "idempotency_key": {"$type": "string"},
                            }
                        },
                        {
                            "$group": {
                                "_id": {
                                    "user_id": "$user_id",
                                    "idempotency_key": "$idempotency_key",
                                },
                                "count": {"$sum": 1},
                            }
                        },
                        {"$match": {"count": {"$gt": 1}}},
                        {"$limit": 1},
                    ])), None)
                    if duplicate is not None:
                        raise RuntimeError(
                            "Duplicate operation idempotency keys prevent "
                            "creation of the required unique index. Resolve "
                            "duplicate operation records before restarting."
                        )
                    collection.drop_index(name)
                try:
                    collection.create_index(
                        keys,
                        unique=True,
                        partialFilterExpression=partial_filter,
                    )
                except DuplicateKeyError as exc:
                    raise RuntimeError(
                        "Duplicate operation idempotency keys prevent creation "
                        "of the required unique index. Resolve duplicate "
                        "operation records before restarting."
                    ) from exc
                continue
            try:
                unique = (
                    collection is self.memories
                    and keys[-1][0] == "memory_id"
                ) or collection is self.review_schedule or (
                    collection is self.memory_usage_events
                    and keys == [("event_id", 1)]
                ) or (
                    collection is self.reviews
                    and keys == [("review_id", 1)]
                )
                collection.create_index(keys, unique=unique)
            except Exception:
                logger.debug("Index creation skipped", exc_info=True)
        try:
            self.memory_usage_events.create_index(
                [("occurred_at", 1)],
                expireAfterSeconds=31 * 24 * 60 * 60,
            )
        except Exception:
            logger.debug("Usage-event TTL index creation skipped", exc_info=True)

    def _set_operation_state(
        self,
        operation_id: str,
        state: OperationState,
        *,
        session: Any | None = None,
        **fields: Any,
    ) -> None:
        now = utc_now()
        session_options = _session_kwargs(session)
        operation = self.operations.find_one(
            {"_id": operation_id},
            **session_options,
        )
        history_entry = {"state": state.value, "at": now}
        if operation:
            current_state = OperationState(operation["state"])
            if (
                state != current_state
                and state not in self._transitions.get(current_state, set())
            ):
                raise ValueError(
                    f"Invalid operation transition: "
                    f"{current_state.value} -> {state.value}"
                )
            previous_history = list(operation.get("state_history") or [])
            if not previous_history or previous_history[-1].get("state") != state.value:
                previous_history.append(history_entry)
            operation_history = previous_history
        else:
            operation_history = [history_entry]
        update = {
            "$set": {
                "state": state.value,
                "updated_at": now,
                "state_history": operation_history,
                **fields,
            }
        }
        operation_filter: dict[str, Any] = {"_id": operation_id}
        if operation:
            operation_filter["state"] = operation["state"]
        operation_result = self.operations.update_one(
            operation_filter,
            update,
            **session_options,
        )
        if (
            operation
            and getattr(operation_result, "matched_count", 1) == 0
        ):
            latest_operation = self.operations.find_one(
                {"_id": operation_id},
                **session_options,
            )
            if (
                not latest_operation
                or latest_operation.get("state") != state.value
            ):
                raise RuntimeError(
                    f"Operation state changed concurrently: {operation_id}"
                )
            operation = latest_operation
        journal = self.journals.find_one(
            {"operation_id": operation_id},
            **session_options,
        )
        if journal:
            journal_history = list(journal.get("state_history") or [])
            if not journal_history or journal_history[-1].get("state") != state.value:
                journal_history.append(history_entry)
            self.journals.update_one(
                {"operation_id": operation_id},
                {"$set": {
                    "state": state.value,
                    "updated_at": now,
                    "state_history": journal_history,
                }},
                **session_options,
            )

    def _finish_operation(
        self,
        operation_id: str,
        *,
        error: str | None = None,
        session: Any | None = None,
    ) -> None:
        state = (
            OperationState.RECOVERY_REQUIRED
            if error is not None
            else OperationState.COMPLETED
        )
        self._set_operation_state(
            operation_id,
            state,
            session=session,
            **({"error": error} if error is not None else {"completed_at": utc_now()}),
        )
        self.journals.update_one(
            {"operation_id": operation_id},
            {"$set": {
                "state": state.value,
                "updated_at": utc_now(),
                "error": error,
                "completed_at": utc_now() if error is None else None,
            }},
            **_session_kwargs(session),
        )

    def _find_candidates(self, memory: MemorySchema) -> tuple[list[MemoryCandidate], list[str]]:
        errors: list[str] = []
        candidates_by_source: dict[str, dict[str, MemoryCandidate]] = {}

        def add_candidate(source: str, candidate: MemoryCandidate) -> None:
            source_candidates = candidates_by_source.setdefault(source, {})
            if (
                candidate.memory.memory_id in source_candidates
                or len(source_candidates) >= self.candidate_limit
            ):
                return
            source_candidates[candidate.memory.memory_id] = candidate

        query = {"user_id": memory.user_id, "status": {"$ne": "archived"}}
        try:
            exact = self.memories.find(
                {
                    "user_id": memory.user_id,
                    "status": {"$ne": "archived"},
                    "fingerprint": _fingerprint(memory).value,
                },
            ).limit(self.candidate_limit)
            for document in exact:
                candidate = _record(document)
                add_candidate(
                    "fingerprint",
                    MemoryCandidate(candidate, "fingerprint", 1.0),
                )
        except Exception as exc:
            errors.append(f"fingerprint:{exc!r}")

        metadata = memory.metadata
        metadata_terms = sorted(_metadata_terms(metadata))
        fact_key = _metadata_fact_key(metadata)
        metadata_clauses: list[dict[str, Any]] = []
        if fact_key:
            metadata_clauses.append({"metadata.fact_key": fact_key})
        if metadata_terms:
            metadata_clauses.extend(
                {f"metadata.{key}": {"$in": metadata_terms}}
                for key in ("aliases", "tags", "topics", "deduplication_keys")
            )
        if metadata_clauses:
            try:
                for document in self.memories.find({
                    "user_id": memory.user_id,
                    "status": {"$ne": "archived"},
                    "$or": metadata_clauses,
                }).limit(self.candidate_limit):
                    candidate = _record(document)
                    add_candidate(
                        "metadata",
                        MemoryCandidate(candidate, "metadata", 1.0),
                    )
            except Exception as exc:
                errors.append(f"metadata:{exc!r}")

        # Entity-endpoint retrieval is deliberately independent of predicate
        # direction. Paraphrases often encode the same proposition with inverse
        # edges (for example User -> FAVORITE_LANGUAGE -> Python versus
        # Python -> LIKED_BY -> User), so subject/predicate-only lookup misses
        # candidates before semantic comparison can even run.
        entity_names = {
            entity.name.strip()
            for entity in memory.entities
            if isinstance(entity.name, str)
            and entity.name.strip()
            and _normalise_entity(entity.name) not in {
                "user", "the user", "assistant", "the assistant"
            }
        }
        for relation in memory.relationships:
            for endpoint in (relation.subject, relation.object):
                if (
                    isinstance(endpoint, str)
                    and endpoint.strip()
                    and _normalise_entity(endpoint) not in {
                        "user", "the user", "assistant", "the assistant"
                    }
                ):
                    entity_names.add(endpoint.strip())
        if entity_names:
            try:
                entity_patterns = [
                    re.compile("^" + re.escape(name) + "$", re.IGNORECASE)
                    for name in sorted(entity_names)
                ]
                for document in self.memories.find({
                    "user_id": memory.user_id,
                    "status": {"$ne": "archived"},
                    "entities.name": {"$in": entity_patterns},
                }).limit(self.candidate_limit):
                    candidate = _record(document)
                    existing_names = {
                        _normalise_entity(str(entity.get("name", "")))
                        for entity in candidate.raw.get("entities", [])
                        if isinstance(entity, Mapping)
                    }
                    incoming_names = {
                        _normalise_entity(name) for name in entity_names
                    }
                    overlap = len(existing_names & incoming_names) / max(
                        1, len(existing_names | incoming_names)
                    )
                    add_candidate(
                        "entity",
                        MemoryCandidate(candidate, "entity", overlap),
                    )
            except Exception as exc:
                errors.append(f"entity:{exc!r}")

        if memory.relationships:
            subject_names = {
                _normalise(relation.subject)
                for relation in memory.relationships
            }
            subject_names.update(
                _normalise_entity(relation.subject)
                for relation in memory.relationships
            )
            predicate_names = {
                _dedup_predicate(relation.predicate)
                for relation in memory.relationships
                if _dedup_predicate(relation.predicate)
                not in _ASSERTION_WRAPPER_PREDICATES
            }
            subject_names.update({"user", "the user"})
            employment_aliases = [
                "WORKS_AT", "WORKED_AT", "WORK_AT", "EMPLOYED_AT",
                "IS_EMPLOYED_AT", "TEAM_MEMBER_AT", "MEMBER_AT",
                "MEMBER_OF", "MEMBEROF", "TEAM_MEMBER_OF", "PART_OF",
                "WORKS_FOR", "EMPLOYED_BY", "BELONGS_TO_TEAM",
            ]
            predicate_aliases = {
                "employment": employment_aliases,
                "employment_current": employment_aliases,
                "employment_ended": employment_aliases,
                "HAS_NAME": ["HAS_NAME", "IS_NAMED", "NAME_IS", "NAMED"],
            }
            try:
                for canonical in predicate_names:
                    if len(
                        candidates_by_source.get("relationship", {})
                    ) >= self.candidate_limit:
                        break
                    aliases = predicate_aliases.get(canonical, [canonical])
                    subject_pattern = "^(?:" + "|".join(
                        re.escape(name) for name in subject_names if name
                    ) + ")$"
                    relationship_query = {
                        "user_id": memory.user_id,
                        "status": {"$ne": "archived"},
                        "relationships": {
                            "$elemMatch": {
                                "subject": {"$regex": subject_pattern, "$options": "i"},
                                "predicate": {
                                    "$in": [
                                        re.compile("^" + re.escape(alias) + "$", re.IGNORECASE)
                                        for alias in aliases
                                    ]
                                },
                            }
                        },
                    }
                    for document in self.memories.find(relationship_query).limit(
                        self.candidate_limit
                    ):
                        candidate = _record(document)
                        add_candidate(
                            "relationship",
                            MemoryCandidate(candidate, "relationship", 1.0),
                        )
                        if len(
                            candidates_by_source.get("relationship", {})
                        ) >= self.candidate_limit:
                            break
            except Exception as exc:
                errors.append(f"relationship:{exc!r}")

        try:
            incoming_terms = _tokens(memory.content + " " + memory.summary)
            cursor = self.memories.find(query)
            # PyMongo cursors accept sort(key, direction), while lightweight
            # in-memory adapters and test doubles may return ordinary lists,
            # whose sort() has a different signature. Keep both adapters valid.
            if isinstance(cursor, list):
                cursor = sorted(
                    cursor,
                    key=lambda document: str(document.get("updated_at") or ""),
                    reverse=True,
                )
                cursor = cursor[: self.candidate_limit * 3]
            else:
                cursor = cursor.sort("updated_at", -1).limit(
                    self.candidate_limit * 3
                )
            for document in cursor:
                candidate = _record(document)
                candidate_terms = _tokens(candidate.content + " " + candidate.summary)
                overlap = len(incoming_terms & candidate_terms) / max(1, len(incoming_terms | candidate_terms))
                if overlap >= 0.20:
                    add_candidate(
                        "structural",
                        MemoryCandidate(candidate, "structural", overlap),
                    )
                if len(candidates_by_source.get("structural", {})) >= self.candidate_limit:
                    break
        except Exception as exc:
            errors.append(f"mongo:{exc!r}")

        if self.pinecone is not None and self.embedding_function is not None:
            try:
                vector_started = time.monotonic()
                logger.info(
                    "Candidate search started: backend=pinecone memory_id=%s",
                    memory.memory_id,
                )
                embedding_started = time.monotonic()
                vector = self.embedding_function(embedding_text(memory.model_dump()))
                logger.info(
                    "Candidate embedding completed: memory_id=%s ms=%d dimensions=%d",
                    memory.memory_id,
                    int((time.monotonic() - embedding_started) * 1000),
                    len(vector),
                )
                query_started = time.monotonic()
                logger.info(
                    "Pinecone vector query started: memory_id=%s timeout=%.1fs",
                    memory.memory_id,
                    getattr(self, "pinecone_query_timeout_seconds", 15.0),
                )
                result = self.pinecone.query(
                    vector=vector,
                    top_k=self.candidate_limit,
                    namespace=memory.user_id,
                    include_metadata=True,
                    timeout=getattr(self, "pinecone_query_timeout_seconds", 15.0),
                )
                logger.info(
                    "Pinecone vector query completed: memory_id=%s ms=%d matches=%d",
                    memory.memory_id,
                    int((time.monotonic() - query_started) * 1000),
                    len(result.get("matches", [])),
                )
                for match in result.get("matches", []):
                    score = float(match.get("score", 0))
                    if score >= self.vector_min_score and match.get("id"):
                        document = self.memories.find_one({"user_id": memory.user_id, "memory_id": match["id"]})
                        if document and document.get("status") != "archived":
                            candidate = _record(document)
                            add_candidate(
                                "vector",
                                MemoryCandidate(candidate, "vector", score),
                            )
            except Exception as exc:
                logger.warning(
                    "Pinecone candidate search degraded for memory_id=%s after %.2fs: %r",
                    memory.memory_id,
                    time.monotonic() - vector_started if "vector_started" in locals() else 0.0,
                    exc,
                )
                errors.append(f"pinecone:{exc!r}")

        neo4j = getattr(self, "neo4j", None)
        if neo4j is not None:
            try:
                entity_keys = {
                    _normalise_entity(entity.name).casefold()
                    for entity in memory.entities
                    if entity.name.strip()
                }
                subject_keys = {
                    _normalise_entity(relation.subject).casefold()
                    for relation in memory.relationships
                    if relation.subject.strip()
                }
                predicates = {
                    normalize_relationship_predicate(relation.predicate)
                    for relation in memory.relationships
                    if relation.predicate.strip()
                }
                dependency_map = (
                    memory.metadata.get("depends_on", {})
                    if isinstance(memory.metadata, Mapping)
                    else {}
                )
                if isinstance(dependency_map, Mapping):
                    for dependent, dependency in dependency_map.items():
                        if not isinstance(dependent, str) or not isinstance(dependency, str):
                            continue
                        dependent_key = _normalise_entity(dependent).casefold()
                        dependency_key = _normalise_entity(dependency).casefold()
                        if not dependent_key or not dependency_key:
                            continue
                        entity_keys.update((dependent_key, dependency_key))
                        subject_keys.add(dependent_key)
                        predicates.add("DEPENDS_ON")
                entity_keys.update(subject_keys)
                object_keys = {
                    _normalise_entity(relation.object).casefold()
                    for relation in memory.relationships
                    if relation.object.strip()
                }
                entity_keys.update(object_keys)
                if entity_keys:
                    graph_query = """
                    MATCH (m:Memory {user_id: $user_id, status: 'active'})
                          -[:MENTIONS]->(e:Entity {user_id: $user_id})
                    WHERE e.key IN $entity_keys
                    WITH DISTINCT m
                    OPTIONAL MATCH (s:Entity {user_id: $user_id})-[r]->()
                    WHERE r.user_id = $user_id
                      AND r.memory_id = m.memory_id
                      AND r.predicate IN $predicates
                      AND s.key IN $subject_keys
                    WITH m, count(DISTINCT r) AS relationship_matches
                    RETURN m.memory_id AS memory_id, relationship_matches
                    ORDER BY relationship_matches DESC, m.updated_at DESC
                    LIMIT $limit
                    """
                    graph_started = time.monotonic()
                    logger.info(
                        "Candidate search started: backend=neo4j memory_id=%s timeout=%.1fs",
                        memory.memory_id,
                        getattr(self, "neo4j_query_timeout_seconds", 15.0),
                    )
                    from neo4j import Query
                    with neo4j.session() as session:
                        graph_rows = session.run(
                            Query(
                                graph_query,
                                timeout=getattr(self, "neo4j_query_timeout_seconds", 15.0),
                            ),
                            user_id=memory.user_id,
                            entity_keys=sorted(entity_keys),
                            subject_keys=sorted(subject_keys),
                            predicates=sorted(predicates),
                            limit=self.candidate_limit,
                        )
                        for row in graph_rows:
                            memory_id = row.get("memory_id")
                            if not isinstance(memory_id, str):
                                continue
                            document = self.memories.find_one({
                                "user_id": memory.user_id,
                                "memory_id": memory_id,
                                "status": {"$ne": "archived"},
                            })
                            if document is None:
                                continue
                            candidate = _record(document)
                            score = (
                                1.0
                                if row.get("relationship_matches", 0)
                                else 0.5
                            )
                            add_candidate(
                                "graph",
                                MemoryCandidate(candidate, "graph", score),
                            )
                    logger.info(
                        "Neo4j candidate search completed: memory_id=%s ms=%d",
                        memory.memory_id,
                        int((time.monotonic() - graph_started) * 1000),
                    )
            except Exception as exc:
                logger.warning(
                    "Neo4j candidate search degraded for memory_id=%s: %r",
                    memory.memory_id,
                    exc,
                )
                errors.append(f"neo4j:{exc!r}")

        source_backend = {
            "fingerprint": "mongodb",
            "metadata": "mongodb",
            "relationship": "mongodb",
            "entity": "mongodb",
            "structural": "mongodb",
            "vector": "pinecone",
            "graph": "neo4j",
        }

        def source_confidence(candidate: MemoryCandidate) -> float:
            if candidate.source == "fingerprint":
                return 1.0
            if candidate.source == "metadata":
                return 0.72
            if candidate.source == "relationship":
                return 0.78
            if candidate.source == "entity":
                return 0.68
            if candidate.source == "structural":
                return min(0.75, max(0.0, candidate.score))
            if candidate.source == "vector":
                return min(1.0, max(0.0, candidate.score))
            if candidate.source == "graph":
                return 0.55 + 0.20 * min(1.0, max(0.0, candidate.score))
            return 0.0

        evidence_by_memory: dict[str, list[MemoryCandidate]] = {}
        for source_candidates in candidates_by_source.values():
            for candidate in source_candidates.values():
                evidence_by_memory.setdefault(
                    candidate.memory.memory_id,
                    [],
                ).append(candidate)

        fused: dict[str, MemoryCandidate] = {}
        evidence_scores: dict[str, dict[str, float]] = {}
        support_counts: dict[str, int] = {}
        for memory_id, evidence in evidence_by_memory.items():
            best_by_backend: dict[str, float] = {}
            for candidate in evidence:
                backend = source_backend[candidate.source]
                best_by_backend[backend] = max(
                    best_by_backend.get(backend, 0.0),
                    source_confidence(candidate),
                )
            exact = any(candidate.source == "fingerprint" for candidate in evidence)
            fusion_score = (
                1.0
                if exact
                else 1.0 - math.prod(
                    1.0 - score for score in best_by_backend.values()
                )
            )
            primary = max(
                evidence,
                key=lambda candidate: (
                    candidate.source == "fingerprint",
                    source_confidence(candidate),
                ),
            )
            fused[memory_id] = MemoryCandidate(
                primary.memory,
                primary.source,
                primary.score,
                {
                    **dict(primary.metadata),
                    "retrieval_sources": tuple(sorted(
                        candidate.source for candidate in evidence
                    )),
                    "backend_evidence": dict(best_by_backend),
                    "fusion_score": fusion_score,
                },
            )
            evidence_scores[memory_id] = best_by_backend
            support_counts[memory_id] = len(best_by_backend)

        limit = self.candidate_limit
        exact_matches = sorted(
            (
                candidate for candidate in fused.values()
                if candidate.source == "fingerprint"
            ),
            key=lambda candidate: candidate.memory.memory_id,
        )
        selected: list[MemoryCandidate] = exact_matches[:limit]
        selected_ids = {candidate.memory.memory_id for candidate in selected}

        backend_candidates: dict[str, list[str]] = {}
        for memory_id, backends in evidence_scores.items():
            if fused[memory_id].source == "fingerprint":
                continue
            for backend in backends:
                backend_candidates.setdefault(backend, []).append(memory_id)

        for memory_ids in backend_candidates.values():
            memory_ids.sort(
                key=lambda memory_id: (
                    float(fused[memory_id].metadata["fusion_score"]),
                    support_counts[memory_id],
                    max(evidence_scores[memory_id].values(), default=0.0),
                ),
                reverse=True,
            )
        backend_order = sorted(
            backend_candidates,
            key=lambda backend: (
                float(fused[backend_candidates[backend][0]].metadata["fusion_score"])
                if backend_candidates[backend]
                else 0.0
            ),
            reverse=True,
        )
        while len(selected) < limit:
            added = False
            for backend in backend_order:
                next_id = next(
                    (
                        memory_id
                        for memory_id in backend_candidates[backend]
                        if memory_id not in selected_ids
                    ),
                    None,
                )
                if next_id is None:
                    continue
                selected.append(fused[next_id])
                selected_ids.add(next_id)
                added = True
                if len(selected) == limit:
                    break
            if not added:
                break

        return selected, errors

    def _evaluate(self, incoming: MemorySchema, candidates: Iterable[MemoryCandidate]) -> EvidenceEvaluation:
        incoming_terms = _tokens(incoming.content + " " + incoming.summary)
        incoming_metadata = incoming.metadata
        incoming_metadata_terms = _metadata_terms(incoming_metadata)
        incoming_fact_key = _metadata_fact_key(incoming_metadata)
        records: list[EvidenceRecord] = []
        qualifier_superset_requires_jev = False
        for candidate in candidates:
            other = candidate.memory
            other_metadata = other.raw.get("metadata") or {}
            if not isinstance(other_metadata, Mapping):
                other_metadata = {}
            other_metadata_terms = _metadata_terms(other_metadata)
            other_fact_key = _metadata_fact_key(other_metadata)
            other_terms = _tokens(other.content + " " + other.summary)
            incoming_meaningful_terms = _meaningful_content_tokens(
                incoming.content
            )
            other_meaningful_terms = _meaningful_content_tokens(other.content)
            shared_meaningful_terms = (
                incoming_meaningful_terms & other_meaningful_terms
            )
            same_category = _normalise(incoming.category) == _normalise(other.category)
            content_extension = bool(
                len(other_meaningful_terms) >= 2
                and len(shared_meaningful_terms) >= 2
                and len(shared_meaningful_terms) / len(other_meaningful_terms) >= 0.9
                and len(incoming_meaningful_terms - other_meaningful_terms) >= 3
            )
            content_similarity = max(
                len(incoming_terms & other_terms) / max(1, len(incoming_terms | other_terms)),
                SequenceMatcher(
                    None,
                    _normalise(incoming.content),
                    _normalise(other.content),
                ).ratio(),
            )
            semantic = content_similarity
            relationship_score = self._relationship_similarity(incoming, other.raw)
            semantic = max(semantic, relationship_score)
            incoming_relationships = {
                (
                    _normalise_entity(relation.subject),
                    self._canonical_predicate_for_memory(
                        relation.predicate, f"{incoming.content} {incoming.summary} {incoming.source.evidence or ''}"
                    ),
                    _normalise_relationship_object(
                        self._canonical_predicate_for_memory(
                            relation.predicate,
                            f"{incoming.content} {incoming.summary} {incoming.source.evidence or ''}",
                        ),
                        relation.object,
                    ),
                )
                for relation in incoming.relationships
            }
            existing_relationships = {
                (
                    _normalise_entity(str(relation.get("subject", ""))),
                    self._canonical_predicate(str(relation.get("predicate", ""))),
                    _normalise_relationship_object(self._canonical_predicate(str(relation.get("predicate", ""))), str(relation.get("object", ""))),
                )
                for relation in other.raw.get("relationships", [])
                if isinstance(relation, Mapping)
            }
            incoming_endpoint_pairs = {
                frozenset((
                    _normalise_entity(relation.subject),
                    _normalise_relationship_object(self._canonical_predicate_for_memory(relation.predicate, f"{incoming.content} {incoming.summary} {incoming.source.evidence or ''}"), relation.object),
                ))
                for relation in incoming.relationships
            }
            existing_endpoint_pairs = {
                frozenset((subject, obj))
                for subject, _predicate, obj in existing_relationships
            }
            shared_endpoint_pair = bool(
                incoming_endpoint_pairs & existing_endpoint_pairs
            )
            reversed_endpoint_pair = any(
                (incoming_subject, incoming_object)
                == (existing_object, existing_subject)
                for incoming_subject, _predicate, incoming_object
                in incoming_relationships
                for existing_subject, _predicate, existing_object
                in existing_relationships
            )
            incoming_subjects = {value[0] for value in incoming_relationships}
            existing_subjects = {value[0] for value in existing_relationships}
            incoming_predicates = {value[1] for value in incoming_relationships}
            existing_predicates = {value[1] for value in existing_relationships}
            incoming_objects = {value[2] for value in incoming_relationships}
            existing_objects = {value[2] for value in existing_relationships}
            relationship_superset = (
                bool(existing_relationships)
                and incoming_relationships > existing_relationships
            )
            complementary_predicates = bool(
                incoming_subjects & existing_subjects
                and incoming_predicates
                and existing_predicates
                and incoming_predicates.isdisjoint(existing_predicates)
                and (
                    content_extension
                    or (
                        shared_endpoint_pair
                        and not incoming_objects & existing_objects
                    )
                )
            )
            vector_similarity = (
                max(0.0, min(1.0, candidate.score))
                if candidate.source == "vector"
                else 0.0
            )
            semantic = max(semantic, vector_similarity)
            metadata_overlap = (
                len(incoming_metadata_terms & other_metadata_terms)
                / max(1, len(incoming_metadata_terms | other_metadata_terms))
            )
            same_fact_key = bool(incoming_fact_key and incoming_fact_key == other_fact_key)
            semantic = max(semantic, metadata_overlap * 0.70)
            if same_fact_key:
                semantic = max(semantic, 0.70)
            if content_extension:
                semantic = max(semantic, 0.80)
            complementary_relationships = (
                complementary_predicates and semantic >= 0.35
            )
            structural = 1.0 if (
                same_fact_key
                or bool(incoming_metadata_terms & other_metadata_terms)
                or relationship_score >= 0.80
                or (
                    shared_endpoint_pair
                    and bool(incoming_predicates & existing_predicates)
                    and semantic >= 0.35
                )
                or (
                    reversed_endpoint_pair
                    and incoming.memory_type == "semantic"
                    and semantic >= 0.65
                )
                or content_extension
                or complementary_relationships
                or (
                    same_category
                    and (
                    not incoming.relationships
                    or not other.raw.get("relationships", [])
                    )
                )
                # Vector similarity retrieves plausible candidates; it is
                # not proof that two propositions describe the same fact.
                # Structural identity must come from shared fact/relationship
                # evidence, not category plus embedding proximity.
            ) else 0.0
            # A strict relationship superset contains an additional assertion,
            # not merely a richer version of the existing fact. Keep it as a
            # separate memory rather than updating or suppressing the old one.
            shared_relationships_for_extension = (
                incoming_relationships & existing_relationships
            )
            # Only the shared proposition's object anchors an elaborating
            # edge. Sharing the generic actor ("User") is not enough: User
            # WORKS_AT Google plus User USES C++ is two independent claims.
            shared_claim_objects = {
                obj for _subject, _predicate, obj
                in shared_relationships_for_extension
            }
            additional_edges = incoming_relationships - existing_relationships
            additional_edges_extend_shared_object = bool(
                additional_edges
                and shared_claim_objects
                and all(
                    subject in shared_claim_objects or obj in shared_claim_objects
                    for subject, _predicate, obj in additional_edges
                )
            )
            existing_claim_terms = _meaningful_content_tokens(other.content)
            incoming_claim_terms = _meaningful_content_tokens(incoming.content)
            existing_claim_coverage = (
                len(existing_claim_terms & incoming_claim_terms)
                / max(1, len(existing_claim_terms))
            )
            same_claim_with_supported_qualifier = bool(
                shared_relationships_for_extension
                and additional_edges_extend_shared_object
                and existing_claim_coverage >= 0.65
            )
            if same_claim_with_supported_qualifier:
                qualifier_superset_requires_jev = True
                # One exact edge must not inflate similarity for a larger
                # multi-claim extraction. Compare the whole proposition text
                # and send borderline supersets to JEV.
                semantic = min(semantic, content_similarity)
            if relationship_superset and not same_claim_with_supported_qualifier:
                structural = 0.0
            temporal_evaluation = self._temporal(incoming, other.raw)
            same_normalized_content = _normalise(incoming.content) == _normalise(other.content)
            periods_are_distinct = temporal_evaluation.relation in {"later", "historical"}
            temporal_information_mismatches = (
                temporal_evaluation.relation == "unknown"
                and temporal_evaluation.incoming_period_known
                != temporal_evaluation.existing_period_known
            )
            same_relationship_fact = bool(
                incoming_relationships
                and incoming_relationships == existing_relationships
            )
            incoming_raw_predicates = {
                normalize_relationship_predicate(relation.predicate)
                for relation in incoming.relationships
            }
            existing_raw_predicates = {
                normalize_relationship_predicate(str(relation.get("predicate", "")))
                for relation in other.raw.get("relationships", [])
                if isinstance(relation, Mapping)
            }
            predicate_synonym_equivalence = bool(
                same_relationship_fact
                and incoming_raw_predicates != existing_raw_predicates
            )
            periods_differ = (
                temporal_evaluation.incoming_period_known
                and temporal_evaluation.existing_period_known
                and (
                    temporal_evaluation.incoming_start,
                    temporal_evaluation.incoming_end,
                )
                != (
                    temporal_evaluation.existing_start,
                    temporal_evaluation.existing_end,
                )
            )
            incoming_period_is_contained = (
                same_relationship_fact
                and temporal_evaluation.incoming_start is not None
                and temporal_evaluation.incoming_end is not None
                and temporal_evaluation.existing_start is not None
                and temporal_evaluation.existing_end is not None
                and temporal_evaluation.existing_start
                <= temporal_evaluation.incoming_start
                and temporal_evaluation.incoming_end
                <= temporal_evaluation.existing_end
            )
            incoming_extends_period = (
                temporal_evaluation.incoming_start is not None
                and temporal_evaluation.incoming_end is not None
                and temporal_evaluation.existing_start is not None
                and temporal_evaluation.existing_end is not None
                and (
                    temporal_evaluation.incoming_start
                    < temporal_evaluation.existing_start
                    or temporal_evaluation.incoming_end
                    > temporal_evaluation.existing_end
                )
            )
            mergeable_periods = (
                temporal_evaluation.relation == "overlapping"
                and periods_differ
                and same_relationship_fact
                and incoming_extends_period
            )

            contradiction = self._contradiction(incoming, other.raw)
                
            fingerprint_match = (
                _fingerprint(incoming).value == other.fingerprint.value
            )

            
            # Treat paraphrased employment predicates and minor organization
            # spelling differences as the same fact, but require a one-to-one
            # match for the complete relationship set. A shared employment
            # edge must never hide an additional assertion in the incoming fact.
            existing_relationship_rows = [
                relation
                for relation in other.raw.get("relationships", [])
                if isinstance(relation, Mapping)
            ]
            employment_identity_match = (
                len(incoming.relationships) == len(existing_relationship_rows)
                and bool(incoming.relationships)
            )
            if employment_identity_match:
                unmatched_existing = list(existing_relationship_rows)
                for incoming_relation in incoming.relationships:
                    match_index = next(
                        (
                            index
                            for index, existing_relation in enumerate(unmatched_existing)
                            if self._canonical_predicate(
                                incoming_relation.predicate
                            ) == "employment"
                            and self._canonical_predicate(
                                str(existing_relation.get("predicate", ""))
                            ) == "employment"
                            and _normalise_entity(incoming_relation.subject)
                            == _normalise_entity(
                                str(existing_relation.get("subject", ""))
                            )
                            and _relationship_objects_equivalent(
                                "employment",
                                incoming_relation.object,
                                str(existing_relation.get("object", "")),
                            )
                        ),
                        None,
                    )
                    if match_index is None:
                        employment_identity_match = False
                        break
                    unmatched_existing.pop(match_index)

            # Derive identity from validated propositions, not optional
            # extractor metadata. Additional edges over the same endpoints
            # can be alternate articulations of a single-valued fact.
            shared_relationships = incoming_relationships & existing_relationships
            shared_endpoint_pairs = {
                (subject, obj) for subject, _predicate, obj in shared_relationships
            }
            same_single_value_fact = any(
                predicate in _SINGLE_VALUE_PREDICATES
                for _subject, predicate, _obj in shared_relationships
            )
            extra_edges_restate_same_fact = all(
                (subject, obj) in shared_endpoint_pairs
                for subject, _predicate, obj in (
                    incoming_relationships - existing_relationships
                )
            )
            relationship_identity_match = bool(
                same_single_value_fact
                and extra_edges_restate_same_fact
                and shared_relationships
            )

            identity_match = (
                fingerprint_match
                or (
                    same_normalized_content
                    and not periods_differ
                )
                or same_relationship_fact
                or relationship_identity_match
                or incoming_period_is_contained
                or (
                    employment_identity_match
                    and not periods_differ
                )
            )

            identity = 1.0 if (
                identity_match
                and not mergeable_periods
                and not periods_are_distinct
                and not temporal_information_mismatches
                and not contradiction.detected
            ) else 0.0

            
            
            # A correction is candidate-specific: the incoming and existing
            # memories must address the same subject/predicate slot and assert
            # different values. Do not mark unrelated candidates as corrections.
            existing_slots = {
                (
                    _normalise_entity(str(relation.get("subject", ""))),
                    self._canonical_predicate(str(relation.get("predicate", ""))),
                    _normalise_relationship_object(
                        self._canonical_predicate(str(relation.get("predicate", ""))),
                        str(relation.get("object", "")),
                    ),
                )
                for relation in other.raw.get("relationships", [])
                if isinstance(relation, Mapping)
            }
            correction_scope_matches = any(
                self._canonical_predicate(relation.predicate)
                in _SINGLE_VALUE_PREDICATES
                and any(
                    subject == _normalise_entity(relation.subject)
                    and predicate == self._canonical_predicate(relation.predicate)
                    and obj != _normalise_relationship_object(self._canonical_predicate(relation.predicate), relation.object)
                    for subject, predicate, obj in existing_slots
                )
                for relation in incoming.relationships
            )
            explicit_correction = bool(
                contradiction.conflict_type == "state_transition"
                or (
                    correction_scope_matches
                    and (
                        _is_explicit_correction(
                            f"{incoming.content} {incoming.summary} "
                            f"{incoming.source.evidence or ''}"
                        )
                        or incoming.metadata.get("explicit_correction") is True
                        or re.search(
                            r"\b(?:my|the user's|user's)?\s*"
                            r"(?:name|birthday|birth date|pronouns|title|role|"
                            r"home|address)\s+(?:is|are)\b",
                            incoming.content,
                            flags=re.IGNORECASE,
                        )
                    )
                )
            )
            incoming_reliability = incoming.source.reliability
            existing_source = other.raw.get("source") or {}
            existing_reliability = (
                existing_source.get("reliability")
                if isinstance(existing_source, Mapping)
                else None
            )
            reasons: list[str] = []
            if fingerprint_match:
                reasons.append("exact fingerprint")

            if identity and not fingerprint_match:
                reasons.append("non-fingerprint identity match")
            if relationship_score:
                reasons.append(
                    f"relationship similarity: {relationship_score:.3f}"
                )

            if contradiction.detected:
                reasons.append(
                    f"contradiction detected: {contradiction.conflict_type}"
                )
            if structural:
                reasons.append("same category")
            if same_fact_key:
                reasons.append("matching metadata fact_key")
            elif incoming_metadata_terms & other_metadata_terms:
                reasons.append("overlapping metadata aliases or tags")
            if contradiction.detected:
                reasons.append(contradiction.reason)
            if vector_similarity:
                reasons.append("vector semantic similarity")
            if content_extension:
                reasons.append("incoming content extends the existing fact")
            if mergeable_periods:
                reasons.append(
                    "same relationship fact has overlapping, different periods"
                )
            if complementary_relationships:
                reasons.append(
                    "related facts have complementary relationship predicates"
                )
            if contradiction.detected:
                reasons.append(f"conflict type: {contradiction.conflict_type}")
            if explicit_correction:
                reasons.append("explicit current-value correction")
            if incoming_reliability is not None or existing_reliability is not None:
                reasons.append("source reliability compared when available")
            temporal_score = {
                "overlapping": 1.0,
                "unknown": 0.5,
                "later": 0.0,
                "historical": 0.0,
            }[temporal_evaluation.relation]
            typed_relation = compare_type_details(
                incoming.model_dump(mode="python"),
                other.raw,
            )
            # Relationship-set structure takes precedence over broad typed
            # content similarity. A strict superset with an unrelated extra
            # edge is a distinct proposition; a connected, source-supported
            # elaboration is a JEV case rather than an automatic typed update.
            if relationship_superset:
                typed_relation = (
                    "generic" if same_claim_with_supported_qualifier else "distinct"
                )

            # A redundant alternate edge over the exact same endpoints does
            # not add a second proposition when those endpoints already share
            # a validated single-valued fact (for example HAS_NAME Alex plus
            # IDENTICAL_TO Alex). Preserve duplicate identity before generic
            # type-detail comparison can classify the extra edge as distinct.
            if relationship_identity_match and not contradiction.detected:
                typed_relation = "duplicate"

            # Canonical predicate aliases (IS_STUDYING/STUDYING -> LEARNING)
            # represent the same proposition. Keep that identity when the
            # source predicates differ, but do not override typed updates when
            # the relationship predicate itself is unchanged (for example,
            # an assertion_status change on the same semantic fact).
            if (
                predicate_synonym_equivalence
                and not contradiction.detected
                and not periods_are_distinct
                and not temporal_information_mismatches
                and not mergeable_periods
            ):
                typed_relation = "duplicate"

            # Semantic similarity is candidate-generation evidence, not proof
            # that two claims are the same proposition. When both memories
            # have explicit relationships but share no subject/predicate slot,
            # they describe different facts (for example, Python IS_A a
            # programming language vs. Python USED_IN software development).
            # Keep both rather than allowing category/tag/vector overlap to
            # turn one proposition into an UPDATE of the other.
            incoming_subjects = {
                _normalise_entity(relation.subject)
                for relation in incoming.relationships
            }
            existing_subjects = {
                _normalise_entity(str(relation.get("subject", "")))
                for relation in other.raw.get("relationships", [])
                if isinstance(relation, Mapping)
            }
            # Subject-only comparison misclassifies inverse graph encodings.
            # Shared unordered endpoints make the pair eligible for semantic
            # comparison; they do not themselves prove proposition identity.
            distinct_propositions = bool(
                typed_relation == "generic"
                and incoming_subjects
                and existing_subjects
                and incoming_subjects.isdisjoint(existing_subjects)
                and not shared_endpoint_pair
                and not same_normalized_content
            )
            if distinct_propositions:
                typed_relation = "distinct"

            type_match = typed_relation not in {"type_mismatch", "distinct"}
            # A lifecycle transition is defined by the same source-grounded
            # actor/object pair, so it remains comparable even if extraction
            # assigned different memory types to the in-progress and completed
            # representations.
            if contradiction.conflict_type == "state_transition":
                type_match = True
            if not type_match:
                identity = 0.0
                structural = 0.0
                contradiction = ContradictionResult(
                    False,
                    True,
                    "memory types or event/procedure identities differ",
                )
                temporal_score = 0.0
                mergeable_periods = False
                complementary_relationships = False
            elif typed_relation == "duplicate":
                structural = 1.0

                if not contradiction.detected:
                    identity = 1.0
                    contradiction = ContradictionResult(
                        False,
                        True,
                        "same typed memory details",
                    )
                else:
                    identity = 0.0
            elif typed_relation in {
                "event_extension",
                "procedure_update",
                "semantic_update",
            }:
                identity = 0.0
                semantic = max(semantic, 0.85)
                structural = 1.0

                # Never erase a contradiction already detected from relationships.
                if not contradiction.detected:
                    contradiction = ContradictionResult(
                        False,
                        True,
                        "compatible type-specific detail change",
                    )
            elif (
                typed_relation == "conflict"
                and contradiction.conflict_type != "state_transition"
            ):
                identity = 0.0
                semantic = max(semantic, 0.85)
                structural = 1.0
                contradiction = ContradictionResult(
                    True,
                    False,
                    "the same event or procedure has conflicting ordered details",
                    "typed_structure",
                )
                mergeable_periods = False
            if (
                type_match
                and typed_relation in {"generic", "duplicate"}
                and not periods_are_distinct
                and not temporal_information_mismatches
                and not mergeable_periods
                and (
                    same_relationship_fact
                    or relationship_identity_match
                )
                and not contradiction.detected
            ):
                # Restore identity only for a genuinely duplicate proposition.
                # Do not override typed updates, period coexistence, period
                # merges, or the unknown-vs-known time-scope safeguard.
                identity = 1.0
            if typed_relation != "generic":
                reasons.append(f"type-specific comparison: {typed_relation}")
            records.append(EvidenceRecord(
                other.memory_id, identity, semantic, structural, temporal_score,
                1.0, contradiction.detected, tuple(reasons),
                temporal_evaluation.relation,
                temporal_evaluation.incoming_period_known,
                temporal_evaluation.existing_period_known,
                content_extension,
                contradiction.conflict_type,
                explicit_correction,
                incoming_reliability,
                float(existing_reliability)
                if isinstance(existing_reliability, (int, float))
                else None,
                incoming.confidence,
                float(other.raw.get("confidence", 0.0)),
                correction_scope_matches,
                mergeable_periods,
                complementary_relationships,
                type_match,
                typed_relation,
            ))
        ambiguous = any(
            r.memory_type_match
            and (
                r.contradiction
                or (r.structural and 0.35 <= r.semantic < 0.80)
            )
            for r in records
        )
        return EvidenceEvaluation(
            incoming.memory_id,
            tuple(records),
            ambiguous or qualifier_superset_requires_jev,
        )

    @staticmethod
    def _canonical_predicate(predicate: str) -> str:
        return _dedup_predicate(predicate)

    @staticmethod
    def _canonical_predicate_for_memory(predicate: str, content: str) -> str:
        # Some extractors still emit NOT_WORKS_AT for "no longer works at".
        # Interpret that edge as an ended employment state only when the
        # source text explicitly contains a cessation cue; timeless denials
        # retain their negative polarity.
        normalized = normalize_relationship_predicate(predicate)
        if normalized in {"WORKS_AT", "NOT_WORKS_AT"} and re.search(
            r"\b(?:no longer|no more|stopped working|left)\b",
            content or "",
            flags=re.IGNORECASE,
        ):
            return "employment_ended"
        return _dedup_predicate(normalized)

    def _relationship_similarity(
        self,
        incoming: MemorySchema,
        existing: Mapping[str, Any],
    ) -> float:
        incoming_relationships = {
            (
                _normalise_entity(r.subject),
                self._canonical_predicate(r.predicate),
                _normalise_relationship_object(
                    self._canonical_predicate(r.predicate), r.object
                ),
            )
            for r in incoming.relationships
        }
        existing_relationships = {
            (
                _normalise_entity(r.get("subject", "")),
                self._canonical_predicate(r.get("predicate", "")),
                _normalise_relationship_object(self._canonical_predicate(r.get("predicate", "")), r.get("object", "")),
            )
            for r in existing.get("relationships", [])
        }
        if not incoming_relationships or not existing_relationships:
            return 0.0

        scores: list[float] = []
        for incoming_subject, incoming_predicate, incoming_object in incoming_relationships:
            for existing_subject, existing_predicate, existing_object in existing_relationships:
                subject_match = SequenceMatcher(None, incoming_subject, existing_subject).ratio()
                predicate_match = 1.0 if incoming_predicate == existing_predicate else 0.0
                object_match = SequenceMatcher(None, incoming_object, existing_object).ratio()
                scores.append(subject_match * predicate_match * object_match)
        return max(scores, default=0.0)

    def _temporal(self, incoming: MemorySchema, existing: Mapping[str, Any]) -> TemporalEvaluation:
        incoming_reference = (
            incoming.source.timestamp.date()
            if incoming.source.timestamp and not incoming.source.timestamp_inferred
            else None
        )
        old_source = existing.get("source") or {}
        old_timestamp = old_source.get("timestamp")
        if isinstance(old_source, Mapping) and old_source.get("timestamp_inferred"):
            old_timestamp = None
        if isinstance(old_timestamp, str):
            try:
                old_timestamp = datetime.fromisoformat(
                    old_timestamp.replace("Z", "+00:00")
                )
            except ValueError:
                old_timestamp = None
        old_reference = (
            old_timestamp.date()
            if isinstance(old_timestamp, datetime)
            else old_timestamp if isinstance(old_timestamp, date) else None
        )
        incoming_timespan = incoming.timespan.model_dump()
        incoming_temporal_text = (
            f"{incoming.content} {incoming.summary} "
            f"{incoming.source.evidence or ''}"
        )
        incoming_tracks_employment_period = any(
            self._canonical_predicate_for_memory(
                relation.predicate, incoming_temporal_text
            ) == "employment"
            for relation in incoming.relationships
        )
        new_period = _period(incoming_timespan, reference_date=incoming_reference)
        if new_period is None:
            inferred = _explicit_timespan(incoming_temporal_text)
            if inferred:
                new_period = _period(inferred, reference_date=incoming_reference)
        # "Currently" is often ordinary aspect language ("currently learning"),
        # not a date boundary. Infer an open-ended validity period from that
        # cue only for employment facts, where current-vs-historical tenure is
        # explicitly part of lifecycle comparison.
        if (
            new_period is None
            and incoming_tracks_employment_period
            and _is_current_assertion(incoming_temporal_text)
        ):
            new_period = (
                incoming_reference or utc_now().date(),
                date.max,
            )

        old_timespan = existing.get("timespan") or {}
        old_temporal_text = (
            f"{existing.get('content', '')} {existing.get('summary', '')}"
        )
        old_relationships = existing.get("relationships") or []
        existing_tracks_employment_period = any(
            isinstance(relation, Mapping)
            and self._canonical_predicate_for_memory(
                str(relation.get("predicate", "")), old_temporal_text
            ) == "employment"
            for relation in old_relationships
        )
        old_period = _period(old_timespan, reference_date=old_reference)
        if old_period is None:
            inferred = _explicit_timespan(old_temporal_text)
            if inferred:
                old_period = _period(inferred, reference_date=old_reference)
        if (
            old_period is None
            and existing_tracks_employment_period
            and _is_current_assertion(old_temporal_text)
        ):
            old_period = (
                old_reference or utc_now().date(),
                date.max,
            )
        if new_period is None or old_period is None:
            return TemporalEvaluation(
                "unknown",
                True,
                "one or both facts have no parseable time period",
                new_period is not None,
                old_period is not None,
                new_period[0] if new_period else None,
                new_period[1] if new_period else None,
                old_period[0] if old_period else None,
                old_period[1] if old_period else None,
            )
        if new_period[0] > old_period[1]:
            return TemporalEvaluation(
                "later", True, "periods do not overlap", True, True,
                *new_period, *old_period,
            )
        if new_period[1] < old_period[0]:
            return TemporalEvaluation(
                "historical", True, "periods do not overlap", True, True,
                *new_period, *old_period,
            )
        return TemporalEvaluation(
            "overlapping", True, "periods overlap", True, True,
            *new_period, *old_period,
        )

    def _contradiction(self, incoming: MemorySchema, existing: Mapping[str, Any]) -> ContradictionResult:
        old_relationships = {
            (_normalise_entity(r.get("subject", "")), self._canonical_predicate(r.get("predicate", "")))
            for r in existing.get("relationships", [])
        }
        old_values = {
            (
                _normalise_entity(r.get("subject", "")),
                self._canonical_predicate(r.get("predicate", "")),
                _normalise_relationship_object(
                    self._canonical_predicate(r.get("predicate", "")),
                    r.get("object", ""),
                ),
            )
            for r in existing.get("relationships", [])
        }
        # Lifecycle transitions compare the same actor and object across
        # different state predicates. They are supersessions, not unrelated
        # propositions and not in-place edits.
        lifecycle_transitions = {
            ("LEARNING", "LEARNING_COMPLETED"),
            ("employment", "employment_ended"),
        }
        for relation in incoming.relationships:
            incoming_subject = _normalise_entity(relation.subject)
            incoming_predicate = self._canonical_predicate_for_memory(
                relation.predicate, f"{incoming.content} {incoming.summary} {incoming.source.evidence or ''}"
            )
            incoming_object = _normalise_relationship_object(
                incoming_predicate, relation.object
            )
            for old_subject, old_predicate, old_object in old_values:
                if (
                    incoming_subject == old_subject
                    and incoming_object == old_object
                    and (old_predicate, incoming_predicate) in lifecycle_transitions
                ):
                    return ContradictionResult(
                        True,
                        True,
                        "incoming relationship advances the same fact to a later lifecycle state",
                        "state_transition",
                    )

        for relation in incoming.relationships:
            key = (
                _normalise_entity(relation.subject),
                self._canonical_predicate_for_memory(
                        relation.predicate, f"{incoming.content} {incoming.summary} {incoming.source.evidence or ''}"
                    ),
            )
            # Generic speech-act edges (e.g. User --STATES--> whole sentence)
            # are extraction wrappers, not propositions with fact cardinality.
            if key[1] in _ASSERTION_WRAPPER_PREDICATES:
                continue
            temporal = self._temporal(incoming, existing)
            if temporal.relation in {"later", "historical"}:
                continue
            existing_validity = existing.get("validity") or {}
            if (
                isinstance(existing_validity, Mapping)
                and (
                    existing_validity.get("is_current") is False
                    or existing_validity.get("valid_until") is not None
                )
            ):
                continue
            matching_objects = [
                value for value in old_values
                if value[:2] == key
            ]
            incoming_object = _normalise_relationship_object(key[1], relation.object)

            inverse_predicate = _opposite_predicate(key[1])
            if inverse_predicate:
                inverse_match = any(
                    value[0] == key[0]
                    and value[1] == inverse_predicate
                    and _relationship_objects_equivalent(
                        inverse_predicate,
                        value[2],
                        incoming_object,
                    )
                    for value in old_values
                )
                if inverse_match:
                    return ContradictionResult(
                        True,
                        True,
                        "incoming relationship explicitly negates the existing relationship for the same subject and object",
                        "negation",
                    )

            same_object = any(
                _relationship_objects_equivalent(
                    key[1],
                    value[2],
                    incoming_object,
                )
                for value in matching_objects
            )


            if key in old_relationships and not same_object:
                conflict_type = (
                    "single_valued"
                    if key[1] in _SINGLE_VALUE_PREDICATES
                    else "potentially_single_valued"
                )
                if key[1] == "HAS_NAME":
                    return ContradictionResult(
                        True,
                        True,
                        "single-valued HAS_NAME changed; supersede the current name",
                        conflict_type,
                    )
                return ContradictionResult(
                    True,
                    conflict_type != "multi_valued",
                    "same subject/predicate has a different object",
                    conflict_type,
                )
        return ContradictionResult(False, True, "no conflicting relationship values")

    def _decide(self, incoming: MemorySchema, evaluation: EvidenceEvaluation) -> DeduplicationDecision:
        records = tuple(
            record
            for record in evaluation.records
            if record.memory_type_match
        )
        exact = next(
            (
                r for r in records
                if r.identity == 1.0 and not r.contradiction
            ),
            None,
        )
        state_transition = next(
            (
                r for r in records
                if r.conflict_type == "state_transition"
                and r.temporal_relation not in {"later", "historical"}
            ),
            None,
        )
        typed_conflict = next(
            (r for r in records if r.type_relation == "conflict"),
            None,
        )
        event_extension = next(
            (
                r for r in records
                if r.type_relation == "event_extension"
                and not r.contradiction
            ),
            None,
        )
        typed_update = next(
            (
                r for r in records
                if r.type_relation in {"procedure_update", "semantic_update"}
                and not r.contradiction
            ),
            None,
        )
        mergeable_periods = next(
            (r for r in records if r.mergeable_periods),
            None,
        )
        conflicting = next((r for r in records if r.contradiction), None)
        if exact:
            action, confidence, explanation = Operation.NO_OP, 1.0, "incoming fingerprint is already represented"
            target = exact.candidate_id
        elif state_transition:
            action = Operation.SUPERSEDE
            confidence = max(0.90, min(0.99, incoming.confidence))
            explanation = (
                "the incoming fact advances the same subject and object to a "
                "later lifecycle state; preserve the prior state as history"
            )
            target = state_transition.candidate_id
        elif typed_conflict:
            target = typed_conflict.candidate_id
            if typed_conflict.explicit_correction:
                action = Operation.UPDATE
                confidence = max(0.90, min(0.99, incoming.confidence))
                explanation = (
                    "the incoming explicit correction replaces conflicting "
                    "typed event or procedure details"
                )
            else:
                action = Operation.NEEDS_REVIEW
                confidence = max(0.50, min(0.79, typed_conflict.semantic))
                explanation = (
                    "the same event or procedure has conflicting details; "
                    "preserve both versions pending review"
                )
        elif event_extension:
            action = Operation.MERGE
            confidence = max(0.85, min(0.99, event_extension.semantic))
            explanation = (
                "new details extend the same identified event; merge the "
                "event details while retaining the source evidence"
            )
            target = event_extension.candidate_id
        elif typed_update:
            action = Operation.UPDATE
            confidence = max(0.85, min(0.99, typed_update.semantic))
            explanation = (
                "the same semantic assertion or identified procedure has "
                "new type-specific details"
            )
            target = typed_update.candidate_id
        elif mergeable_periods:
            action = Operation.MERGE
            confidence = 0.95
            explanation = (
                "The same fact covers overlapping periods; merge the "
                "period bounds and retain both sources."
            )
            target = mergeable_periods.candidate_id
        elif conflicting:
            target = conflicting.candidate_id
            incoming_reliability = conflicting.incoming_source_reliability
            existing_reliability = conflicting.existing_source_reliability
            reliability_delta = (
                incoming_reliability - existing_reliability
                if incoming_reliability is not None
                and existing_reliability is not None
                else 0.0
            )
            confidence_delta = (
                conflicting.incoming_confidence
                - conflicting.existing_confidence
            )
            if conflicting.temporal_relation in {"later", "historical"}:
                action = Operation.COEXIST
                confidence = 0.95
                explanation = (
                    "The facts describe distinct periods or a potentially "
                    "multi-valued relationship; preserve both."
                )
            elif conflicting.explicit_correction:
                action = Operation.SUPERSEDE
                confidence = max(0.90, min(0.99, conflicting.incoming_confidence))
                explanation = (
                    "the incoming fact explicitly corrects the conflicting "
                    "current value"
                )
            elif conflicting.conflict_type == "multi_valued":
                action = Operation.COEXIST
                confidence = 0.95
                explanation = (
                    "the relationship may hold for multiple values; preserve "
                    "both facts"
                )
            elif (
                conflicting.conflict_type != "multi_valued"
                and (
                    reliability_delta >= 0.20
                    or (
                        confidence_delta >= 0.30
                        and conflicting.incoming_confidence >= 0.95
                    )
                )
            ):
                action = Operation.SUPERSEDE
                confidence = min(0.99, max(0.80, conflicting.incoming_confidence))
                explanation = (
                    "explicit correction or stronger incoming evidence "
                    "supersedes the current single-valued fact"
                )
            elif (
                conflicting.conflict_type != "multi_valued"
                and (
                    reliability_delta <= -0.20
                    or (
                        confidence_delta <= -0.30
                        and conflicting.existing_confidence >= 0.95
                    )
                )
            ):
                action = Operation.REJECT_CANDIDATE
                confidence = max(
                    0.80,
                    min(
                        0.99,
                        conflicting.existing_confidence
                        if reliability_delta <= -0.20
                        else conflicting.existing_confidence
                        - conflicting.incoming_confidence
                        + 0.5,
                    ),
                )
                explanation = (
                    "existing single-valued fact has materially stronger "
                    "source reliability or evidence"
                )
            else:
                action = Operation.NEEDS_REVIEW
                confidence = max(0.50, min(0.79, conflicting.semantic))
                explanation = (
                    "overlapping single-valued facts conflict, but the "
                    "available correction, source reliability, and confidence "
                    "evidence do not safely identify a winner"
                )
        elif records:
            best = max(records, key=lambda r: (r.semantic, r.structural, r.temporal))
            if best.temporal == 0.0:
                action, confidence, explanation, target = (
                    Operation.COEXIST,
                    0.85,
                    "similar fact describes a distinct non-overlapping period",
                    None,
                )
            elif (
                best.temporal_relation == "unknown"
                and best.incoming_period_known != best.existing_period_known
            ):
                action, confidence, explanation, target = (
                    Operation.CREATE,
                    0.85,
                    "time-bounded fact cannot be safely merged with a fact "
                    "whose time period is unknown",
                    None,
                )
            elif best.complementary_relationships:
                action, confidence, explanation, target = (
                    Operation.REVIEW,
                    best.semantic,
                    "related facts have complementary relationships; use JEv "
                    "to decide whether they form one memory",
                    best.candidate_id,
                )
            elif best.semantic >= 0.80 and best.structural:
                action, confidence, explanation, target = Operation.UPDATE, best.semantic, "same fact with additional or corrected detail", best.candidate_id
            elif best.semantic >= 0.65 and best.structural:
                action, confidence, explanation, target = Operation.REVIEW, best.semantic, "related evidence is ambiguous", best.candidate_id
            else:
                action, confidence, explanation, target = Operation.CREATE, 0.75, "no equivalent fact found", None
        else:
            action, confidence, explanation, target = Operation.CREATE, 1.0, "no candidate memories found", None
        automatic_supersession = bool(
            action == Operation.SUPERSEDE
            and (
                state_transition is not None
                or any(
                    record.explicit_correction
                    and record.correction_scope_matches
                    for record in records
                )
            )
        )
        plan = MutationPlan(action.value, tuple(r.candidate_id for r in records), target)
        return DeduplicationDecision(
            str(uuid.uuid4()), incoming.user_id, action.value,
            tuple(r.candidate_id for r in records), target, explanation, records,
            confidence,
            (
                evaluation.requires_escalation and not automatic_supersession
            )
            or action in {Operation.NEEDS_REVIEW, Operation.REVIEW},
            True,
            plan,
        )

    def process(self, memory: MemorySchema | Mapping[str, Any]) -> dict[str, Any]:
        validated = memory if isinstance(memory, MemorySchema) else MemorySchema.model_validate(memory)
        validated.validate_for_ingestion()
        if validated.source.timestamp is None:
            validated = validated.model_copy(
                update={
                    "source": validated.source.model_copy(
                        update={
                            "timestamp": utc_now(),
                            "timestamp_inferred": True,
                        }
                    )
                }
            )
        if not validated.timespan.start and not validated.timespan.end:
            inferred_timespan = _explicit_timespan(
                f"{validated.content} {validated.summary}"
            )
            if inferred_timespan:
                validated = validated.model_copy(
                    update={
                        "timespan": validated.timespan.model_copy(
                            update=inferred_timespan
                        )
                    }
                )
        operation_query = {
            "user_id": validated.user_id,
            "idempotency_key": validated.memory_id,
        }

        def replay_outcome(operation: Mapping[str, Any]) -> dict[str, Any]:
            state = operation.get("state")
            if state == OperationState.COMPLETED.value:
                return {
                    "status": "already_processed",
                    "result": operation.get("result", {}),
                    "search": {},
                    "operation_id": operation["_id"],
                }
            status = {
                OperationState.RECOVERY_REQUIRED.value: "recovery_required",
                OperationState.RESTORED.value: "restored",
            }.get(state, "already_processing")
            return {
                "status": status,
                "state": state,
                "operation_id": operation["_id"],
            }

        existing_operation = self.operations.find_one(operation_query)
        if existing_operation:
            return replay_outcome(existing_operation)
        operation_id = str(uuid.uuid4())
        try:
            operation_document = {
                "_id": operation_id,
                "user_id": validated.user_id,
                "idempotency_key": validated.memory_id,
                "state": OperationState.RECEIVED.value,
                "state_history": [{
                    "state": OperationState.RECEIVED.value,
                    "at": utc_now(),
                }],
                "created_at": utc_now(),
                "updated_at": utc_now(),
            }
            def create_operation(session: Any | None) -> None:
                session_options = _session_kwargs(session)
                self.operations.insert_one(
                    operation_document,
                    **session_options,
                )
                self._set_operation_state(
                    operation_id,
                    OperationState.ANALYZING,
                    **(
                        {"session": session}
                        if session is not None
                        else {}
                    ),
                )

            self._run_transaction(create_operation)
        except DuplicateKeyError:
            existing_operation = self.operations.find_one(operation_query)
            if existing_operation is None:
                raise
            return replay_outcome(existing_operation)
        try:
            self._resolve_pending_from_exact_fact(validated)
            candidates, errors = self._find_candidates(validated)
            evaluation = self._evaluate(validated, candidates)
            decision = self._decide(validated, evaluation)

            print("\n--- DEDUP DEBUG ---")
            print("Incoming content:", validated.content)
            print("Incoming relationships:", [
                r.model_dump() for r in validated.relationships
            ])
            print("Candidates:", len(candidates))

            for candidate in candidates:
                print({
                    "candidate_id": candidate.memory.memory_id,
                    "candidate_content": candidate.memory.content,
                    "candidate_relationships": candidate.memory.raw.get("relationships"),
                    "candidate_fingerprint": candidate.memory.fingerprint.value,
                    "incoming_fingerprint": _fingerprint(validated).value,
                    "same_fingerprint": (
                        candidate.memory.fingerprint.value == _fingerprint(validated).value
                    ),
                })
            for record in decision.evidence:
                print({
    "candidate_id": record.candidate_id,
    "identity": record.identity,
    "semantic": record.semantic,
    "contradiction": record.contradiction,
    "conflict_type": record.conflict_type,
    "temporal_relation": record.temporal_relation,
    "explicit_correction": record.explicit_correction,
    "reasons": record.reasons,
                })
                

            print("Final operation:", decision.operation)
            print("Explanation:", decision.explanation)
            print("--- END DEBUG ---\n")

            jev_confidence = None
            resolution_note = None
            if (
                not self._jev_disabled
                and candidates
                and decision.operation in {
                    Operation.NEEDS_REVIEW.value,
                    Operation.REVIEW.value,
                    Operation.CONFLICT.value,
                }
                and decision.jev_escalated
                and self.jev is not None
                and decision.confidence < self.strict_confidence
            ):
                try:
                    response = self.jev.decide({
                        "incoming": validated.model_dump(mode="json"),
                        "candidates": [asdict(c.memory) for c in candidates],
                    })
                    jev_confidence = float(response.get("confidence", 0))
                    if jev_confidence >= self.min_confidence:
                        valid, resolution_note = self._validate_jev_response(
                            response, decision, candidates
                        )
                        if valid:
                            decision = self._decision_from_jev(decision, response)
                        else:
                            logger.warning(
                                "JEv could not safely resolve a conflict; "
                                "the conflict was sent for user review."
                            )
                            logger.debug(
                                "JEv conflict decision rejected for memory_id=%s: %s",
                                validated.memory_id,
                                resolution_note,
                            )
                    else:
                        resolution_note = (
                            "JEv confidence was below threshold; the conflict "
                            "requires user review."
                        )
                except (JevError, AttributeError, TypeError, ValueError) as exc:
                    resolution_note = (
                        "JEv did not provide a valid decision; the conflict "
                        "was sent for user review."
                    )
                    logger.warning(
                        "JEv could not safely resolve a conflict; "
                        "the conflict was sent for user review."
                    )
                    logger.debug(
                        "JEv decision failed validation for memory_id=%s: %s",
                        validated.memory_id,
                        exc,
                    )

            valid_decision, validation_note = self._validate_decision(
                decision, candidates
            )
            if not valid_decision:
                logger.warning(
                    "A deduplication conflict could not be resolved safely; "
                    "the memory was sent for user review."
                )
                logger.debug(
                    "Deduplication decision rejected for memory_id=%s: %s",
                    validated.memory_id,
                    validation_note,
                )
                resolution_note = validation_note
                decision = DeduplicationDecision(
                    decision.decision_id,
                    decision.user_id,
                    Operation.NEEDS_REVIEW.value,
                    decision.source_memory_ids,
                    decision.target_memory_id
                    if decision.target_memory_id
                    in {candidate.memory.memory_id for candidate in candidates}
                    else None,
                    validation_note,
                    decision.evidence,
                    min(decision.confidence, 0.79),
                    False,
                    decision.reversible,
                    MutationPlan(
                        Operation.NEEDS_REVIEW.value,
                        decision.source_memory_ids,
                        decision.target_memory_id,
                    ),
                )

            resolution_action = decision.operation
            if resolution_action in {
                Operation.REVIEW.value,
                Operation.CONFLICT.value,
            }:
                resolution_action = Operation.NEEDS_REVIEW.value
                resolution_note = resolution_note or decision.explanation

            needs_manual_review = resolution_action == Operation.NEEDS_REVIEW.value
            automatic_review_resolution = (
                resolution_action == Operation.KEEP_BOTH.value
            )

            conflict_resolution = None
            if resolution_action in {
                Operation.COEXIST.value,
                Operation.KEEP_BOTH.value,
                Operation.NEEDS_REVIEW.value,
                Operation.REJECT_CANDIDATE.value,
            }:
                conflict_resolution = {
                    "action": resolution_action,
                    "conflict_type": next(
                        (
                            record.conflict_type
                            for record in decision.evidence
                            if record.contradiction
                        ),
                        "temporal_or_semantic",
                    ),
                    "target_memory_id": decision.target_memory_id,
                    "confidence": decision.confidence,
                    "jev_confidence": jev_confidence,
                    "explanation": resolution_note or decision.explanation,
                    "evidence": [
                        asdict(record) for record in decision.evidence
                    ],
                    "recorded_at": utc_now(),
                }
                if resolution_action != Operation.REJECT_CANDIDATE.value:
                    metadata = dict(validated.metadata)
                    metadata["conflict_resolution"] = conflict_resolution
                    validated = validated.model_copy(update={"metadata": metadata})

            if resolution_action == Operation.REJECT_CANDIDATE.value:
                save_decision = DeduplicationDecision(
                    decision.decision_id,
                    decision.user_id,
                    Operation.NO_OP.value,
                    decision.source_memory_ids,
                    decision.target_memory_id,
                    decision.explanation,
                    decision.evidence,
                    decision.confidence,
                    decision.jev_escalated,
                    decision.reversible,
                    MutationPlan(
                        Operation.NO_OP.value,
                        decision.source_memory_ids,
                        decision.target_memory_id,
                    ),
                )
            elif resolution_action in {
                Operation.COEXIST.value,
                Operation.KEEP_BOTH.value,
                Operation.NEEDS_REVIEW.value,
                Operation.CONFLICT.value,
                Operation.REVIEW.value,
            }:
                save_decision = DeduplicationDecision(
                    decision.decision_id,
                    decision.user_id,
                    Operation.CREATE.value,
                    decision.source_memory_ids,
                    None,
                    decision.explanation,
                    decision.evidence,
                    decision.confidence,
                    decision.jev_escalated,
                    decision.reversible,
                    MutationPlan(
                        Operation.CREATE.value,
                        decision.source_memory_ids,
                        None,
                    ),
                )
            else:
                save_decision = decision

            self._set_operation_state(
                operation_id,
                OperationState.DECIDED,
                decision=asdict(decision),
                **(
                    {"conflict_resolution": conflict_resolution}
                    if conflict_resolution
                    else {}
                ),
            )
            def commit_mutation(session: Any | None) -> dict[str, Any]:
                session_options = _session_kwargs(session)
                if session is None:
                    result = self._apply(
                        validated,
                        save_decision,
                        operation_id,
                    )
                else:
                    result = self._apply(
                        validated,
                        save_decision,
                        operation_id,
                        session=session,
                    )
                if needs_manual_review:
                    created_at = utc_now()
                    self.reviews.insert_one({
                        "review_id": operation_id,
                        "user_id": validated.user_id,
                        "memory_id": validated.memory_id,
                        "status": "pending",
                        "decision": resolution_action,
                        "target_memory_id": decision.target_memory_id,
                        "existing_memory_id": decision.target_memory_id,
                        "candidate_memory_ids": [
                            candidate.memory.memory_id
                            for candidate in candidates
                        ],
                        "suggested_action": None,
                        "explanation": (
                            resolution_note or decision.explanation
                        ),
                        "confidence": decision.confidence,
                        "jev_confidence": jev_confidence,
                        "conflict_resolution": conflict_resolution,
                        "created_at": created_at,
                        "next_prompt_at": created_at,
                    }, **session_options)
                    result["review_id"] = operation_id
                elif automatic_review_resolution:
                    resolved_at = utc_now()
                    self.reviews.insert_one({
                        "review_id": operation_id,
                        "user_id": validated.user_id,
                        "memory_id": validated.memory_id,
                        "status": "resolved",
                        "decision": Operation.KEEP_BOTH.value,
                        "target_memory_id": decision.target_memory_id,
                        "existing_memory_id": decision.target_memory_id,
                        "suggested_action": Operation.KEEP_BOTH.value,
                        "action": Operation.KEEP_BOTH.value,
                        "resolved_by": "automatic_conservative",
                        "explanation": conflict_resolution["explanation"],
                        "confidence": decision.confidence,
                        "jev_confidence": jev_confidence,
                        "conflict_resolution": conflict_resolution,
                        "created_at": resolved_at,
                        "resolved_at": resolved_at,
                    }, **session_options)
                result["action"] = resolution_action
                if conflict_resolution:
                    result["conflict_resolution"] = conflict_resolution
                self.operations.update_one(
                    {"_id": operation_id},
                    {"$set": {
                        "result": result,
                        **(
                            {"conflict_resolution": conflict_resolution}
                            if conflict_resolution
                            else {}
                        ),
                    }},
                    **session_options,
                )
                if save_decision.operation in {
                    Operation.NO_OP.value,
                    Operation.REVIEW.value,
                    Operation.CONFLICT.value,
                }:
                    if session is None:
                        self._finish_operation(operation_id)
                    else:
                        self._finish_operation(
                            operation_id,
                            session=session,
                        )
                else:
                    if session is None:
                        self._set_operation_state(
                            operation_id,
                            OperationState.SYNC_PENDING,
                        )
                        self._complete_if_synchronized(operation_id)
                    else:
                        self._set_operation_state(
                            operation_id,
                            OperationState.SYNC_PENDING,
                            session=session,
                        )
                        self._complete_if_synchronized(
                            operation_id,
                            session=session,
                        )
                return result

            result = self._run_transaction(commit_mutation)
            if (
                _is_explicit_correction(validated.content)
                or validated.metadata.get("explicit_correction") is True
            ) and decision.operation == Operation.SUPERSEDE.value:
                self._resolve_pending_after_correction(
                    validated.user_id,
                    decision.target_memory_id,
                )

            return {
                "status": "processed",
                "result": result,
                "search": {"unique_candidates": len(candidates), "errors": errors},
                "operation_id": operation_id,
            }
        except Exception as exc:
            self._finish_operation(operation_id, error=repr(exc))
            raise

    def _complete_if_synchronized(
        self,
        operation_id: str,
        *,
        session: Any | None = None,
    ) -> bool:
        session_options = _session_kwargs(session)
        operation = self.operations.find_one(
            {"_id": operation_id},
            **session_options,
        )
        if operation and operation.get("state") == OperationState.RESTORED.value:
            return True
        rows = list(self.outbox.find(
            {"operation_id": operation_id},
            **session_options,
        ))
        if not rows:
            return False
        enabled_targets = [
            target for target, enabled in self.sync_targets.items() if enabled
        ]
        if any(
            row.get(target, {}).get("status") != "completed"
            for row in rows
            for target in enabled_targets
        ):
            return False
        self._finish_operation(operation_id, session=session)
        return True

    @staticmethod
    def _aggregate_quality(
        previous: Mapping[str, Any],
        incoming: Mapping[str, Any],
        decision_confidence: float,
    ) -> dict[str, Any]:
        """Combine corroborating scores conservatively and keep quality bounded."""
        old_confidence = float(previous.get("confidence", 0.0))
        new_confidence = float(incoming.get("confidence", 0.0))
        corroboration = max(0.0, min(1.0, new_confidence * decision_confidence))
        confidence = old_confidence + (1.0 - old_confidence) * corroboration * 0.25
        importance = (
            0.6 * float(previous.get("importance", 0.0))
            + 0.4 * float(incoming.get("importance", 0.0))
        )
        stability_rank = {"stable": 0, "unknown": 1, "changing": 2, "temporary": 3}
        stability = max(
            (str(previous.get("stability", "unknown")), str(incoming.get("stability", "unknown"))),
            key=lambda value: stability_rank.get(value, 1),
        )
        reusability_values = {"low": 0.25, "medium": 0.60, "high": 0.85}
        reusability_score = (
            0.6 * reusability_values.get(
                str(previous.get("reusability", "low")), 0.25
            )
            + 0.4 * reusability_values.get(
                str(incoming.get("reusability", "low")), 0.25
            )
        )
        reusability = (
            "low" if reusability_score < 0.45
            else "medium" if reusability_score < 0.75
            else "high"
        )
        return {
            "confidence": round(min(1.0, max(0.0, confidence)), 4),
            "importance": round(min(1.0, max(0.0, importance)), 4),
            "stability": stability,
            "reusability": reusability,
        }

    def _decision_from_jev(self, decision: DeduplicationDecision, response: Mapping[str, Any]) -> DeduplicationDecision:
        action = str(response["action"])
        if action in {Operation.CONFLICT.value, Operation.REVIEW.value}:
            action = Operation.NEEDS_REVIEW.value
        elif action == Operation.CREATE.value and decision.operation in {
            Operation.CONFLICT.value,
            Operation.NEEDS_REVIEW.value,
        }:
            action = Operation.KEEP_BOTH.value
        elif action == Operation.NO_OP.value and decision.operation in {
            Operation.CONFLICT.value,
            Operation.NEEDS_REVIEW.value,
        }:
            action = Operation.REJECT_CANDIDATE.value
        target = response.get("target_memory_id", decision.target_memory_id)
        return DeduplicationDecision(
            decision.decision_id, decision.user_id, action, decision.source_memory_ids, target,
            str(response.get("explanation", decision.explanation)), decision.evidence,
            float(response["confidence"]), True, decision.reversible,
            MutationPlan(action, decision.source_memory_ids, target),
        )

    def _validate_jev_response(
        self,
        response: Mapping[str, Any],
        decision: DeduplicationDecision,
        candidates: Iterable[MemoryCandidate],
    ) -> tuple[bool, str]:
        try:
            response_confidence = float(response.get("confidence", 0.0))
        except (TypeError, ValueError):
            return False, "JEv returned an invalid confidence score"
        if not math.isfinite(response_confidence) or not (
            0.0 <= response_confidence <= 1.0
        ):
            return False, "JEv returned an invalid confidence score"
        action = response.get("action")
        target = response.get("target_memory_id")
        candidate_ids = {candidate.memory.memory_id for candidate in candidates}
        target_actions = {
            Operation.NO_OP.value,
            Operation.UPDATE.value,
            Operation.MERGE.value,
            Operation.SUPERSEDE.value,
            Operation.REJECT_CANDIDATE.value,
        }
        if action not in JevClient.ACTIONS:
            return False, "JEv returned an unsupported action"
        if action in target_actions and target not in candidate_ids:
            return False, "JEv selected a target outside the candidate set"

        conflict_record = next(
            (
                record for record in decision.evidence
                if record.candidate_id == target and record.contradiction
            ),
            None,
        ) if action == Operation.SUPERSEDE.value else next(
            (record for record in decision.evidence if record.contradiction),
            None,
        )
        if action == Operation.MERGE.value:
            target_record = next(
                (
                    record for record in decision.evidence
                    if record.candidate_id == target
                ),
                None,
            )
            if target_record is None or target_record.contradiction:
                return False, "JEv merge target is not supported by compatible evidence"
            if target_record.structural <= 0 or target_record.semantic < 0.35:
                return False, "JEv merge target is not sufficiently related"
            if target_record.temporal_relation in {"later", "historical"}:
                return False, "JEv cannot merge facts from distinct time periods"
        if action in {
            Operation.CREATE.value,
            Operation.COEXIST.value,
            Operation.KEEP_BOTH.value,
        } and any(
            record.memory_type_match
            and not record.contradiction
            and record.structural > 0
            and record.semantic >= 0.65
            for record in decision.evidence
        ):
            return False, (
                "JEv cannot create a separate memory while a candidate has "
                "strong shared proposition evidence; choose a match or review"
            )
        if conflict_record is None:
            return True, ""
        if (
            conflict_record.explicit_correction
            and action == Operation.CREATE.value
        ):
            return False, (
                "JEv cannot classify a source-explicit correction as a new "
                "independent fact"
            )
        if action in {
            Operation.UPDATE.value,
            Operation.MERGE.value,
        }:
            return False, "JEv cannot merge/update contradictory evidence"
        if action == Operation.SUPERSEDE.value:
            eligible = (
                conflict_record.conflict_type != "multi_valued"
                and (
                    conflict_record.explicit_correction
                    or (
                        conflict_record.incoming_source_reliability is not None
                        and conflict_record.existing_source_reliability is not None
                        and conflict_record.incoming_source_reliability
                        - conflict_record.existing_source_reliability
                        >= 0.20
                    )
                    or (
                        conflict_record.incoming_confidence
                        - conflict_record.existing_confidence
                        >= 0.30
                        and conflict_record.incoming_confidence >= 0.95
                    )
                )
            )
            if not eligible:
                return False, "supersede lacks deterministic correction or evidence support"
        if action == Operation.REJECT_CANDIDATE.value:
            reliability_wins = (
                conflict_record.existing_source_reliability is not None
                and conflict_record.incoming_source_reliability is not None
                and conflict_record.existing_source_reliability
                - conflict_record.incoming_source_reliability
                >= 0.20
            )
            confidence_wins = (
                conflict_record.existing_confidence >= 0.95
                and conflict_record.incoming_confidence
                - conflict_record.existing_confidence
                <= -0.30
            )
            if not (
                conflict_record.conflict_type != "multi_valued"
                and (reliability_wins or confidence_wins)
            ):
                return False, "rejecting incoming fact lacks stronger existing evidence"
        return True, ""

    @staticmethod
    def _validate_decision(
        decision: DeduplicationDecision,
        candidates: Iterable[MemoryCandidate],
    ) -> tuple[bool, str]:
        candidates_by_id = {
            candidate.memory.memory_id: candidate
            for candidate in candidates
        }
        target_actions = {
            Operation.NO_OP.value,
            Operation.UPDATE.value,
            Operation.MERGE.value,
            Operation.SUPERSEDE.value,
            Operation.REJECT_CANDIDATE.value,
        }
        if decision.operation not in {
            operation.value for operation in Operation
        }:
            return False, "decision action is unsupported"
        if decision.operation in target_actions:
            if decision.target_memory_id not in candidates_by_id:
                return False, "decision target is not in the candidate set"
        elif (
            decision.target_memory_id is not None
            and decision.target_memory_id not in candidates_by_id
        ):
            return False, "decision target is not in the candidate set"

        target_evidence = next(
            (
                record for record in decision.evidence
                if record.candidate_id == decision.target_memory_id
            ),
            None,
        )
        if decision.operation == Operation.NO_OP.value and (
            target_evidence is None or target_evidence.identity != 1.0
        ):
            return False, "duplicate decision lacks exact identity evidence"
        if decision.operation in {
            Operation.UPDATE.value,
            Operation.MERGE.value,
        } and (
            target_evidence is None or target_evidence.contradiction
        ):
            if not (
                decision.operation == Operation.UPDATE.value
                and target_evidence is not None
                and target_evidence.type_relation == "conflict"
                and target_evidence.explicit_correction
            ):
                return False, "update or merge target has contradictory evidence"
        if decision.operation == Operation.MERGE.value and (
            target_evidence is None
            or target_evidence.structural <= 0
            or target_evidence.semantic < 0.35
            or target_evidence.temporal_relation in {"later", "historical"}
        ):
            return False, "merge target lacks compatible, sufficiently related evidence"
        if decision.operation in {
            Operation.SUPERSEDE.value,
            Operation.REJECT_CANDIDATE.value,
        }:
            if target_evidence is None or not target_evidence.contradiction:
                return False, "conflict decision lacks contradiction evidence"
            if target_evidence.temporal_relation in {"later", "historical"}:
                return False, "conflict decision crosses distinct time periods"
            if decision.operation == Operation.SUPERSEDE.value and not (
                target_evidence.conflict_type != "multi_valued"
                and
                target_evidence.explicit_correction
                or (
                    target_evidence.conflict_type != "multi_valued"
                    and
                    target_evidence.incoming_source_reliability is not None
                    and target_evidence.existing_source_reliability is not None
                    and target_evidence.incoming_source_reliability
                    - target_evidence.existing_source_reliability
                    >= 0.20
                )
                or (
                    target_evidence.conflict_type != "multi_valued"
                    and
                    target_evidence.incoming_confidence
                    - target_evidence.existing_confidence
                    >= 0.30
                    and target_evidence.incoming_confidence >= 0.95
                )
            ):
                return False, "supersede lacks correction or stronger evidence"
            if decision.operation == Operation.REJECT_CANDIDATE.value and not (
                target_evidence.conflict_type != "multi_valued"
                and (
                    (
                        target_evidence.existing_source_reliability is not None
                        and target_evidence.incoming_source_reliability is not None
                        and target_evidence.existing_source_reliability
                        - target_evidence.incoming_source_reliability
                        >= 0.20
                    )
                    or (
                        target_evidence.existing_confidence >= 0.95
                        and target_evidence.incoming_confidence
                        - target_evidence.existing_confidence
                        <= -0.30
                    )
                )
            ):
                return False, "rejection lacks stronger existing evidence"
        return True, ""

    def _queue_sync(
        self,
        user_id: str,
        memory_id: str,
        operation_id: str,
        *,
        operation: str = "upsert",
        session: Any | None = None,
    ) -> None:
        now = utc_now()
        self.outbox.update_one(
            {"user_id": user_id, "memory_id": memory_id},
            {
                "$set": {
                    "user_id": user_id,
                    "memory_id": memory_id,
                    "operation": operation,
                    "operation_id": operation_id,
                    "updated_at": now,
                    "pinecone.status": "pending",
                    "pinecone.attempts": 0,
                    "pinecone.error": None,
                    "pinecone.locked_until": None,
                    "pinecone.next_attempt_at": None,
                    "neo4j.status": "pending",
                    "neo4j.attempts": 0,
                    "neo4j.error": None,
                    "neo4j.locked_until": None,
                    "neo4j.next_attempt_at": None,
                },
                "$setOnInsert": {"created_at": now},
                "$inc": {"version": 1},
            },
            upsert=True,
            **_session_kwargs(session),
        )

    def _set_journal_desired_state(
        self,
        operation_id: str,
        documents: Iterable[Mapping[str, Any]],
        *,
        session: Any | None = None,
    ) -> None:
        self.journals.update_one(
            {"operation_id": operation_id},
            {"$set": {"desired_documents": [dict(document) for document in documents]}},
            **_session_kwargs(session),
        )

    def _apply(
        self,
        incoming: MemorySchema,
        decision: DeduplicationDecision,
        operation_id: str,
        *,
        session: Any | None = None,
    ) -> dict[str, Any]:
        session_options = _session_kwargs(session)
        document = incoming.model_dump(mode="python")
        source_evidence = str(
            (document.get("source") or {}).get("evidence") or ""
        )
        lifecycle_evidence = " ".join((
            source_evidence,
            str(document.get("content") or ""),
            str(document.get("summary") or ""),
        ))
        ended_employment = bool(re.search(
            r"\b(?:no longer|no more|stopped working|left)\b",
            lifecycle_evidence,
            flags=re.IGNORECASE,
        ))
        for relationship in document.get("relationships", []):
            if isinstance(relationship, dict):
                predicate = normalize_relationship_predicate(
                    relationship.get("predicate", "")
                )
                if predicate in {"WORKS_AT", "NOT_WORKS_AT"} and ended_employment:
                    predicate = "ENDED_WORKING_AT"
                relationship["predicate"] = predicate
        if ended_employment:
            metadata = document.setdefault("metadata", {})
            if isinstance(metadata, dict) and metadata.get("polarity") == "negative":
                # The source affirms that employment ended; this is a
                # temporal transition, not a timeless negative assertion.
                metadata["polarity"] = "positive"
        document["fingerprint"] = _fingerprint(incoming).value
        document["revision"] = 1
        document["status"] = "active"
        document["sync_status"] = {
            "mongodb": {"status": "completed", "error": None},
            "pinecone": {"status": "pending", "error": None},
            "neo4j": {"status": "pending", "error": None},
        }
        source_snapshot = dict(document.get("source") or {})
        quality_snapshot = {
            "confidence": document["confidence"],
            "importance": document["importance"],
            "stability": document["stability"],
            "reusability": document["reusability"],
            "recorded_at": utc_now(),
        }
        metadata = _canonicalize_dedup_metadata(document.get("metadata") or {})
        metadata["quality_history"] = [
            *metadata.get("quality_history", []),
            quality_snapshot,
        ]
        metadata["last_deduplication"] = {
            "operation_id": operation_id,
            "decision_id": decision.decision_id,
            "action": decision.operation,
            "confidence": decision.confidence,
            "explanation": decision.explanation,
            "evidence": [
                asdict(record)
                for record in decision.evidence
            ],
            "recorded_at": utc_now(),
        }
        document["metadata"] = metadata
        document["provenance_history"] = [source_snapshot]
        originals: list[Mapping[str, Any]] = []
        if decision.target_memory_id:
            target = self.memories.find_one(
                {
                    "user_id": incoming.user_id,
                    "memory_id": decision.target_memory_id,
                },
                **session_options,
            )
            if target:
                originals.append(dict(target))
        if decision.operation == Operation.SUPERSEDE.value:
            # A correction may replace several active values for the same
            # slot, and a lifecycle transition may close several synonymous
            # representations of the same in-progress state.
            for record in decision.evidence:
                if not (
                    record.correction_scope_matches
                    or (
                        record.conflict_type == "state_transition"
                        and record.temporal_relation not in {"later", "historical"}
                    )
                ):
                    continue
                if any(
                    row.get("memory_id") == record.candidate_id
                    for row in originals
                ):
                    continue
                predecessor = self.memories.find_one(
                    {
                        "user_id": incoming.user_id,
                        "memory_id": record.candidate_id,
                    },
                    **session_options,
                )
                if predecessor:
                    originals.append(dict(predecessor))
        existing_incoming = self.memories.find_one({
            "user_id": incoming.user_id,
            "memory_id": incoming.memory_id,
        }, **session_options)
        if (
            decision.operation == Operation.SUPERSEDE.value
            and existing_incoming
            and all(
                row.get("memory_id") != incoming.memory_id
                for row in originals
            )
        ):
            originals.append(dict(existing_incoming))
        now = utc_now()
        journal = MutationJournal(
            operation_id,
            incoming.user_id,
            OperationState.PREPARED.value,
            decision.operation,
            tuple(dict.fromkeys((*decision.source_memory_ids, incoming.memory_id))),
            tuple(originals),
            now,
        )
        journal_document = asdict(journal)
        if decision.operation == Operation.SUPERSEDE.value:
            changed_memory_ids = list(dict.fromkeys(
                [
                    str(row["memory_id"])
                    for row in originals
                    if row.get("memory_id") != incoming.memory_id
                ] + [incoming.memory_id]
            ))
        elif decision.operation == Operation.REJECT_CANDIDATE.value:
            changed_memory_ids = [
                decision.target_memory_id
            ] if decision.target_memory_id else []
        elif decision.operation in {
            Operation.CREATE.value,
            Operation.UPDATE.value,
            Operation.MERGE.value,
            Operation.COEXIST.value,
            Operation.KEEP_BOTH.value,
            Operation.NEEDS_REVIEW.value,
        }:
            changed_memory_ids = [
                decision.target_memory_id or incoming.memory_id
            ]
        else:
            changed_memory_ids = []
        journal_document.update({
            "updated_at": now,
            "error": None,
            "completed_at": None,
            "state_history": list(
                (self.operations.find_one(
                    {"_id": operation_id},
                    **session_options,
                ) or {}).get(
                    "state_history", []
                )
            ),
            "decision_id": decision.decision_id,
            "target_memory_id": decision.target_memory_id,
            "changed_memory_ids": changed_memory_ids,
            "created_memory_ids": (
                [incoming.memory_id]
                if decision.operation in {
                    Operation.CREATE.value,
                    Operation.SUPERSEDE.value,
                    Operation.COEXIST.value,
                    Operation.KEEP_BOTH.value,
                    Operation.NEEDS_REVIEW.value,
                }
                and not (
                    decision.operation == Operation.SUPERSEDE.value
                    and existing_incoming
                )
                else []
            ),
        })
        self.journals.insert_one(journal_document, **session_options)
        self._set_operation_state(
            operation_id,
            OperationState.PREPARED,
            session=session,
        )
        if decision.operation == Operation.NO_OP.value:
            return {"action": decision.operation, "target_memory_id": decision.target_memory_id, "decision_id": decision.decision_id}
        if decision.operation in {
            Operation.REVIEW.value,
            Operation.CONFLICT.value,
        }:
            self.reviews.insert_one({
                "review_id": operation_id,
                "user_id": incoming.user_id,
                "memory_id": incoming.memory_id,
                "status": "pending",
                "decision": decision.operation,
                "target_memory_id": decision.target_memory_id,
                "existing_memory_id": decision.target_memory_id,
                "explanation": decision.explanation,
                "suggested_action": "new",
                "created_at": utc_now(),
            }, **session_options)
            return {
                "action": "review",
                "review_id": operation_id,
                "decision": decision.operation,
                "target_memory_id": decision.target_memory_id,
            }
        self._set_operation_state(
            operation_id,
            OperationState.COMMITTING,
            session=session,
        )
        if decision.operation == Operation.SUPERSEDE.value and originals:
            effective_at = (
                document.get("validity", {}).get("valid_from")
                or document.get("source", {}).get("timestamp")
                or utc_now()
            )
            incoming_validity = dict(document.get("validity") or {})
            incoming_validity["valid_from"] = effective_at
            incoming_validity["valid_until"] = None
            incoming_validity["is_current"] = True
            document["validity"] = incoming_validity

            previous_after_documents: list[dict[str, Any]] = []
            superseded_ids: list[str] = []
            for previous in originals:
                old_id = str(previous["memory_id"])
                if old_id == incoming.memory_id:
                    continue
                old_revision = int(previous.get("revision", 1))
                previous_metadata = dict(previous.get("metadata") or {})
                previous_metadata["superseded"] = {
                    "by_memory_id": incoming.memory_id,
                    "operation_id": operation_id,
                    "at": effective_at,
                    "reason": decision.explanation,
                }
                previous_validity = dict(previous.get("validity") or {})
                previous_validity.update({
                    "valid_until": effective_at,
                    "is_current": False,
                })
                previous_after = dict(previous)
                previous_after.update({
                    "validity": previous_validity,
                    # Keep historical memories queryable; validity.is_current
                    # determines whether this is the current value.
                    "status": "active",
                    "revision": old_revision + 1,
                    "superseded_by": incoming.memory_id,
                    "metadata": previous_metadata,
                    "sync_status": {
                        "mongodb": {"status": "completed", "error": None},
                        "pinecone": {"status": "pending", "error": None},
                        "neo4j": {"status": "pending", "error": None},
                    },
                })
                previous_after_documents.append(previous_after)
                superseded_ids.append(old_id)

            self._set_journal_desired_state(
                operation_id,
                (*previous_after_documents, document),
                session=session,
            )
            for previous_after in previous_after_documents:
                old_id = str(previous_after["memory_id"])
                self.memories.update_one(
                    {"user_id": incoming.user_id, "memory_id": old_id},
                    {"$set": {
                        "validity": previous_after["validity"],
                        "status": "active",
                        "revision": previous_after["revision"],
                        "superseded_by": incoming.memory_id,
                        "metadata": previous_after["metadata"],
                        "sync_status.mongodb.status": "completed",
                        "sync_status.mongodb.error": None,
                        "sync_status.pinecone.status": "pending",
                        "sync_status.pinecone.error": None,
                        "sync_status.neo4j.status": "pending",
                        "sync_status.neo4j.error": None,
                    }},
                    **session_options,
                )
                self._queue_sync(
                    incoming.user_id,
                    old_id,
                    operation_id,
                    session=session,
                )

            if existing_incoming:
                self.memories.replace_one(
                    {
                        "user_id": incoming.user_id,
                        "memory_id": incoming.memory_id,
                    },
                    document,
                    **session_options,
                )
            else:
                self.memories.insert_one(document, **session_options)
            self._queue_sync(
                incoming.user_id,
                incoming.memory_id,
                operation_id,
                session=session,
            )
            return {
                "action": decision.operation,
                "memory_id": incoming.memory_id,
                "superseded_memory_ids": superseded_ids,
                "superseded_memory_id": superseded_ids[0] if superseded_ids else None,
                "decision_id": decision.decision_id,
            }
        if decision.operation == Operation.REJECT_CANDIDATE.value and originals:
            rejected = next(
                (
                    dict(original) for original in originals
                    if original.get("memory_id") == decision.target_memory_id
                ),
                None,
            )
            if rejected is None:
                raise ValueError(
                    "The rejected candidate no longer exists."
                )
            rejected_validity = dict(rejected.get("validity") or {})
            rejected_validity.update({
                "valid_until": now,
                "is_current": False,
            })
            rejected_metadata = dict(rejected.get("metadata") or {})
            rejected_metadata["review_resolution"] = {
                "action": "keep_earlier",
                "operation_id": operation_id,
                "at": now,
                "reason": decision.explanation,
            }
            rejected.update({
                "validity": rejected_validity,
                "metadata": rejected_metadata,
                "revision": int(rejected.get("revision", 1)) + 1,
                "sync_status": {
                    "mongodb": {"status": "completed", "error": None},
                    "pinecone": {"status": "pending", "error": None},
                    "neo4j": {"status": "pending", "error": None},
                },
            })
            self._set_journal_desired_state(
                operation_id,
                (rejected,),
                session=session,
            )
            self.memories.replace_one(
                {
                    "user_id": incoming.user_id,
                    "memory_id": decision.target_memory_id,
                },
                rejected,
                **session_options,
            )
            self._queue_sync(
                incoming.user_id,
                str(decision.target_memory_id),
                operation_id,
                session=session,
            )
            return {
                "action": decision.operation,
                "memory_id": decision.target_memory_id,
                "decision_id": decision.decision_id,
            }
        if decision.operation in {Operation.UPDATE.value, Operation.MERGE.value} and originals:
            previous = originals[0]
            if decision.operation == Operation.MERGE.value:
                previous_content = str(previous.get("content") or "").strip()
                incoming_content = str(document.get("content") or "").strip()
                merge_evidence = next(
                    (
                        record for record in decision.evidence
                        if record.candidate_id == decision.target_memory_id
                    ),
                    None,
                )
                previous_timespan = dict(previous.get("timespan") or {})
                incoming_timespan = dict(document.get("timespan") or {})
                if merge_evidence and merge_evidence.mergeable_periods:
                    merged_timespan = _merge_period_bounds(
                        previous_timespan,
                        incoming_timespan,
                        self._temporal(incoming, previous),
                    )
                    rewritten_content = _rewrite_period_text(
                        previous_content,
                        previous_timespan,
                        merged_timespan,
                    )
                    if rewritten_content == previous_content:
                        rewritten_content = _rewrite_period_text(
                            incoming_content,
                            incoming_timespan,
                            merged_timespan,
                        )
                    document["content"] = rewritten_content or previous_content
                    previous_summary = str(previous.get("summary") or "").strip()
                    incoming_summary = str(document.get("summary") or "").strip()
                    rewritten_summary = _rewrite_period_text(
                        previous_summary,
                        previous_timespan,
                        merged_timespan,
                    )
                    if rewritten_summary == previous_summary:
                        rewritten_summary = _rewrite_period_text(
                            incoming_summary,
                            incoming_timespan,
                            merged_timespan,
                        )
                    document["summary"] = (
                        rewritten_summary or previous_summary or incoming_summary
                    )
                    document["timespan"] = merged_timespan
                elif _normalise(previous_content) != _normalise(incoming_content):
                    document["content"] = _merge_unique_sentences(
                        previous_content,
                        incoming_content,
                    )
                previous_entities = list(previous.get("entities") or [])
                incoming_entities = list(document.get("entities") or [])
                entity_keys = {
                    (
                        _normalise(str(entity.get("name", ""))),
                        _normalise(str(entity.get("type", ""))),
                    )
                    for entity in previous_entities
                    if isinstance(entity, Mapping)
                }
                document["entities"] = [
                    *previous_entities,
                    *[
                        entity for entity in incoming_entities
                        if isinstance(entity, Mapping)
                        and (
                            _normalise(str(entity.get("name", ""))),
                            _normalise(str(entity.get("type", ""))),
                        ) not in entity_keys
                    ],
                ]
                previous_relationships = list(previous.get("relationships") or [])
                incoming_relationships = list(document.get("relationships") or [])
                relationship_keys = {
                    (
                        _normalise(str(relation.get("subject", ""))),
                        _dedup_predicate(str(relation.get("predicate", ""))),
                        _normalise(str(relation.get("object", ""))),
                    )
                    for relation in previous_relationships
                    if isinstance(relation, Mapping)
                }
                document["relationships"] = [
                    *previous_relationships,
                    *[
                        relation for relation in incoming_relationships
                        if isinstance(relation, Mapping)
                        and (
                            _normalise(str(relation.get("subject", ""))),
                            _dedup_predicate(str(relation.get("predicate", ""))),
                            _normalise(str(relation.get("object", ""))),
                        ) not in relationship_keys
                    ],
                ]
            document["revision"] = int(previous.get("revision", 1)) + 1
            document["memory_id"] = decision.target_memory_id
            document["previous_memory_id"] = previous.get("memory_id")
            document.update(
                self._aggregate_quality(previous, document, decision.confidence)
            )
            previous_timespan = dict(previous.get("timespan") or {})
            incoming_timespan = dict(document.get("timespan") or {})
            if (
                decision.operation == Operation.MERGE.value
                and not (merge_evidence and merge_evidence.mergeable_periods)
            ):
                document["timespan"] = _merge_period_bounds(
                    previous_timespan,
                    incoming_timespan,
                    self._temporal(incoming, previous),
                )
            elif decision.operation != Operation.MERGE.value:
                document["timespan"] = {
                    key: incoming_timespan.get(key) or previous_timespan.get(key)
                    for key in ("start", "end")
                }
            previous_validity = dict(previous.get("validity") or {})
            incoming_validity = dict(document.get("validity") or {})
            for key in ("valid_from", "valid_until"):
                if incoming_validity.get(key) is None:
                    incoming_validity[key] = previous_validity.get(key)
            incoming_validity["is_current"] = previous_validity.get(
                "is_current", incoming_validity.get("is_current", True)
            )
            document["validity"] = incoming_validity
            previous_metadata = dict(previous.get("metadata") or {})
            previous_sources = list(previous.get("provenance_history") or [])
            previous_source = previous.get("source")
            if previous_source and (
                not previous_sources or previous_sources[-1] != previous_source
            ):
                previous_sources.append(dict(previous_source))
            document["provenance_history"] = [
                *previous_sources,
                source_snapshot,
            ]
            previous_quality = {
                key: previous.get(key)
                for key in ("confidence", "importance", "stability", "reusability")
            }
            previous_quality["recorded_at"] = utc_now()
            previous_quality_history = list(
                previous_metadata.get("quality_history") or []
            )
            current_quality = {
                key: previous.get(key)
                for key in ("confidence", "importance", "stability", "reusability")
            }
            if not previous_quality_history or any(
                previous_quality_history[-1].get(key) != current_quality.get(key)
                for key in current_quality
            ):
                previous_quality_history.append(previous_quality)
            quality_snapshot = {
                key: document[key]
                for key in ("confidence", "importance", "stability", "reusability")
            }
            quality_snapshot["recorded_at"] = utc_now()
            metadata = {**previous_metadata, **metadata}
            typed_key = {
                "episodic": "episodic_details",
                "semantic": "semantic_details",
                "procedural": "procedural_details",
            }.get(str(document.get("memory_type")))
            if typed_key:
                previous_details = previous.get(typed_key)
                incoming_details = document.get(typed_key)
                target_evidence = next(
                    (
                        record for record in decision.evidence
                        if record.candidate_id == decision.target_memory_id
                    ),
                    None,
                )
                if isinstance(previous_details, Mapping):
                    type_history = metadata.setdefault(
                        "memory_type_history", []
                    )
                    if not isinstance(type_history, list):
                        raise TypeError(
                            "metadata.memory_type_history must be a list."
                        )
                    type_history.append({
                        "revision": int(previous.get("revision", 1)),
                        "memory_type": document.get("memory_type"),
                        "details": dict(previous_details),
                        "source": dict(previous.get("source") or {}),
                        "recorded_at": utc_now(),
                    })
                if (
                    isinstance(previous_details, Mapping)
                    and isinstance(incoming_details, Mapping)
                    and target_evidence is not None
                    and target_evidence.type_relation in {
                        "event_extension",
                        "procedure_update",
                        "semantic_update",
                    }
                ):
                    document[typed_key] = merge_type_details(
                        str(document["memory_type"]),
                        previous,
                        document,
                    )
                elif (
                    typed_key == "procedural_details"
                    and isinstance(incoming_details, Mapping)
                    and target_evidence is not None
                    and target_evidence.type_relation == "conflict"
                ):
                    corrected_details = dict(incoming_details)
                    corrected_details["version"] = max(
                        int(previous_details.get("version") or 1) + 1
                        if isinstance(previous_details, Mapping)
                        else 1,
                        int(incoming_details.get("version") or 1),
                    )
                    document[typed_key] = corrected_details
            metadata["quality_history"] = [
                *previous_quality_history,
                quality_snapshot,
            ]
            metadata["last_deduplication"] = {
                "operation_id": operation_id,
                "decision_id": decision.decision_id,
                "action": decision.operation,
                "confidence": decision.confidence,
                "explanation": decision.explanation,
                "previous_revision": previous.get("revision", 1),
                "evidence": [
                    asdict(record)
                    for record in decision.evidence
                ],
                "recorded_at": utc_now(),
            }
            document["metadata"] = metadata
            fingerprint_input = {
                key: value
                for key, value in document.items()
                if key in MemorySchema.model_fields
            }
            document["fingerprint"] = _fingerprint(
                MemorySchema.model_validate(fingerprint_input),
                revision=int(document["revision"]),
            ).value
            self._set_journal_desired_state(
                operation_id,
                (document,),
                session=session,
            )
            self.memories.replace_one(
                {
                    "user_id": incoming.user_id,
                    "memory_id": decision.target_memory_id,
                },
                document,
                **session_options,
            )
            outbox_memory_id = decision.target_memory_id
        else:
            self._set_journal_desired_state(
                operation_id,
                (document,),
                session=session,
            )
            self.memories.insert_one(document, **session_options)
            outbox_memory_id = incoming.memory_id
        self._queue_sync(
            incoming.user_id,
            outbox_memory_id,
            operation_id,
            session=session,
        )
        return {"action": decision.operation, "memory_id": incoming.memory_id, "target_memory_id": decision.target_memory_id, "decision_id": decision.decision_id}

    def list_pending_reviews(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """List all unresolved reviews for a user, including deferred items."""
        return list(self.reviews.find({"user_id": user_id, "status": "pending"}, limit=limit))

    def _review_memory_document(
        self,
        review: Mapping[str, Any],
        *,
        existing: bool = False,
        session: Any | None = None,
    ) -> Mapping[str, Any] | None:
        memory_field = "existing_memory" if existing else "memory"
        id_field = "existing_memory_id" if existing else "memory_id"
        snapshot = review.get(memory_field)
        memory_id = (
            review.get(id_field)
            or (review.get("target_memory_id") if existing else None)
            or (
                snapshot.get("memory_id")
                if isinstance(snapshot, Mapping)
                else None
            )
        )
        if isinstance(memory_id, str):
            document = self.memories.find_one({
                "user_id": review.get("user_id"),
                "memory_id": memory_id,
            }, **_session_kwargs(session))
            if document is not None:
                return document
        return snapshot if isinstance(snapshot, Mapping) else None

    def _review_memory_schema(
        self,
        review: Mapping[str, Any],
    ) -> MemorySchema:
        document = self._review_memory_document(review)
        if document is None:
            raise ValueError(
                f"Review {review.get('review_id')} references a missing memory."
            )
        return MemorySchema.model_validate({
            key: value
            for key, value in document.items()
            if key in MemorySchema.model_fields
        })

    def _compact_review(self, review: Mapping[str, Any]) -> bool:
        """Replace review snapshots with IDs when their memory records exist."""
        user_id = review.get("user_id")
        if not isinstance(user_id, str):
            return False
        incoming_id = review.get("memory_id")
        incoming_snapshot = review.get("memory")
        if not incoming_id and isinstance(incoming_snapshot, Mapping):
            incoming_id = incoming_snapshot.get("memory_id")
        existing_id = (
            review.get("existing_memory_id")
            or review.get("target_memory_id")
        )
        existing_snapshot = review.get("existing_memory")
        if not existing_id and isinstance(existing_snapshot, Mapping):
            existing_id = existing_snapshot.get("memory_id")

        updates: dict[str, Any] = {}
        unsets: dict[str, str] = {}
        if isinstance(incoming_id, str) and self.memories.find_one({
            "user_id": user_id,
            "memory_id": incoming_id,
        }):
            updates["memory_id"] = incoming_id
            if "memory" in review:
                unsets["memory"] = ""
        if isinstance(existing_id, str) and self.memories.find_one({
            "user_id": user_id,
            "memory_id": existing_id,
        }):
            updates["existing_memory_id"] = existing_id
            if "existing_memory" in review:
                unsets["existing_memory"] = ""
        if review.get("status") == "pending":
            created_at = review.get("created_at")
            if isinstance(created_at, datetime):
                current_due = review.get("next_prompt_at")
                has_been_prompted = bool(review.get("last_prompted_at"))
                has_defer_count = any(
                    review.get(field, 0)
                    for field in (
                        "skip_count",
                        "expired_prompt_count",
                        "invalid_other_count",
                    )
                )
                if not has_been_prompted and not has_defer_count:
                    updates["next_prompt_at"] = created_at
                elif isinstance(current_due, datetime):
                    if current_due.tzinfo is None:
                        current_due = current_due.replace(tzinfo=timezone.utc)
                    updates["next_prompt_at"] = max(current_due, created_at)
                elif current_due is None:
                    updates["next_prompt_at"] = created_at
                if review.get("skip_count") and self._review_is_priority(review):
                    last_prompted = review.get("last_prompted_at")
                    if isinstance(last_prompted, datetime):
                        if last_prompted.tzinfo is None:
                            last_prompted = last_prompted.replace(
                                tzinfo=timezone.utc
                            )
                        priority_due = last_prompted + REVIEW_QUEUE_COOLDOWN
                        current_due = updates.get(
                            "next_prompt_at",
                            review.get("next_prompt_at"),
                        )
                        if (
                            isinstance(current_due, datetime)
                            and current_due > priority_due
                        ):
                            updates["next_prompt_at"] = priority_due
        if not updates and not unsets:
            return False
        update: dict[str, Any] = {}
        if updates:
            update["$set"] = updates
        if unsets:
            update["$unset"] = unsets
        self.reviews.update_one(
            {"review_id": review.get("review_id"), "user_id": user_id},
            update,
        )
        return True

    def record_memory_use(
        self,
        user_id: str,
        memory_id: str,
        *,
        event_id: str | None = None,
    ) -> int:
        """Record one retrieval and return this memory's uses in the last 30 days."""
        if (
            not isinstance(user_id, str)
            or not user_id.strip()
            or not isinstance(memory_id, str)
            or not memory_id.strip()
        ):
            raise ValueError("A valid user_id and memory_id are required.")
        if event_id is not None and (
            not isinstance(event_id, str) or not event_id.strip()
        ):
            raise ValueError("event_id must be a non-empty string.")
        if self.memories.find_one({
            "user_id": user_id,
            "memory_id": memory_id,
        }) is None:
            raise ValueError("No memory with that id exists for this user.")
        event_id = event_id or str(uuid.uuid4())
        previous_event = self.memory_usage_events.find_one({
            "event_id": event_id,
        })
        if previous_event is not None:
            if (
                previous_event.get("user_id") != user_id
                or previous_event.get("memory_id") != memory_id
            ):
                raise ValueError("event_id was already used for another memory.")
            return self._memory_use_count(user_id, memory_id)
        self.memory_usage_events.insert_one({
            "event_id": event_id,
            "user_id": user_id,
            "memory_id": memory_id,
            "occurred_at": utc_now(),
        })
        return self._memory_use_count(user_id, memory_id)

    def _memory_use_count(
        self,
        user_id: str,
        memory_id: str,
        *,
        session: Any | None = None,
    ) -> int:
        cutoff = utc_now() - REVIEW_USAGE_WINDOW
        return sum(
            1
            for _ in self.memory_usage_events.find({
                "user_id": user_id,
                "memory_id": memory_id,
                "occurred_at": {"$gte": cutoff},
            }, **_session_kwargs(session))
        )

    def _review_is_priority(self, review: Mapping[str, Any]) -> bool:
        facts = [
            fact for fact in (
                self._review_memory_document(review),
                self._review_memory_document(
                    review,
                    existing=True,
                ),
            )
            if fact
        ]
        for fact in facts:
            try:
                importance = float(fact.get("importance", 0.0))
            except (TypeError, ValueError):
                continue
            if importance > 0.8:
                return True
        return False

    def next_due_review(self, user_id: str) -> dict[str, Any] | None:
        now = utc_now()
        rows = list(self.reviews.find({
            "user_id": user_id,
            "status": "pending",
        }))
        due = []
        for review in rows:
            next_prompt = review.get("next_prompt_at")
            if next_prompt is None:
                due.append(review)
                continue
            if isinstance(next_prompt, str):
                try:
                    next_prompt = datetime.fromisoformat(
                        next_prompt.replace("Z", "+00:00")
                    )
                except ValueError:
                    logger.warning(
                        "Invalid next_prompt_at for review_id=%s",
                        review.get("review_id"),
                    )
                    continue
            if isinstance(next_prompt, datetime):
                if next_prompt.tzinfo is None:
                    next_prompt = next_prompt.replace(tzinfo=timezone.utc)
                if next_prompt <= now:
                    due.append(review)

        def created_at_key(row: Mapping[str, Any]) -> datetime:
            created_at = row.get("created_at")
            if isinstance(created_at, str):
                try:
                    created_at = datetime.fromisoformat(
                        created_at.replace("Z", "+00:00")
                    )
                except ValueError:
                    created_at = None
            if not isinstance(created_at, datetime):
                return datetime.min.replace(tzinfo=timezone.utc)
            if created_at.tzinfo is None:
                return created_at.replace(tzinfo=timezone.utc)
            return created_at

        if not due:
            return None
        priority_due = [
            review for review in due if self._review_is_priority(review)
        ]
        if priority_due:
            return self._hydrate_review(min(priority_due, key=created_at_key))
        return self._hydrate_review(min(due, key=created_at_key))

    def _hydrate_review(self, review: Mapping[str, Any]) -> dict[str, Any]:
        hydrated = dict(review)
        hydrated["_proposed_memory"] = self._review_memory_document(review)
        hydrated["_existing_memory"] = self._review_memory_document(
            review,
            existing=True,
        )
        return hydrated

    def seconds_until_next_review(
        self,
        user_id: str,
        *,
        maximum_seconds: float = 3600.0,
    ) -> float:
        if maximum_seconds <= 0:
            raise ValueError("maximum_seconds must be greater than zero.")
        now = utc_now()
        reviews = list(self.reviews.find({
            "user_id": user_id,
            "status": "pending",
        }))
        if not reviews:
            return maximum_seconds

        due_times: list[datetime] = []
        for review in reviews:
            next_prompt = review.get("next_prompt_at")
            if isinstance(next_prompt, str):
                try:
                    next_prompt = datetime.fromisoformat(
                        next_prompt.replace("Z", "+00:00")
                    )
                except ValueError:
                    next_prompt = None
            if not isinstance(next_prompt, datetime):
                next_prompt = now
            if next_prompt.tzinfo is None:
                next_prompt = next_prompt.replace(tzinfo=timezone.utc)
            due_times.append(next_prompt)
        seconds = max(0.0, (min(due_times) - now).total_seconds())
        return min(seconds, maximum_seconds)

    def mark_review_prompted(self, user_id: str, review_id: str) -> datetime:
        if self.reviews.find_one({
            "review_id": review_id,
            "user_id": user_id,
            "status": "pending",
        }) is None:
            raise ValueError("No pending review with that id for this user.")
        now = utc_now()
        self.reviews.update_one(
            {"review_id": review_id, "user_id": user_id, "status": "pending"},
            {"$set": {"last_prompted_at": now}},
        )
        self.review_schedule.update_one(
            {"user_id": user_id},
            {
                "$set": {
                    "user_id": user_id,
                    "last_prompted_at": now,
                },
                "$inc": {"prompt_count": 1},
            },
            upsert=True,
        )
        return now

    def expire_pending_review(
        self,
        user_id: str,
        review_id: str,
    ) -> datetime:
        review = self.reviews.find_one({
            "review_id": review_id,
            "user_id": user_id,
            "status": "pending",
        })
        if review is None:
            raise ValueError("No pending review with that id for this user.")
        now = utc_now()
        next_prompt_at = now + REVIEW_QUEUE_COOLDOWN
        self.reviews.update_one(
            {
                "review_id": review_id,
                "user_id": user_id,
                "status": "pending",
            },
            {"$set": {
                "last_prompted_at": now,
                "next_prompt_at": next_prompt_at,
                "last_prompt_outcome": "expired",
            }, "$inc": {"expired_prompt_count": 1}},
        )
        return next_prompt_at

    def skip_pending_review(
        self,
        user_id: str,
        review_id: str,
    ) -> datetime:
        review = self.reviews.find_one({
            "review_id": review_id,
            "user_id": user_id,
            "status": "pending",
        })
        if review is None:
            raise ValueError("No pending review with that id for this user.")
        now = utc_now()
        delay = (
            REVIEW_QUEUE_COOLDOWN
            if self._review_is_priority(review)
            else REVIEW_SKIP_DELAY
        )
        next_prompt_at = now + delay
        self.reviews.update_one(
            {
                "review_id": review_id,
                "user_id": user_id,
                "status": "pending",
            },
            {"$set": {
                "last_prompted_at": now,
                "next_prompt_at": next_prompt_at,
            }, "$inc": {"skip_count": 1}},
        )
        return next_prompt_at

    def defer_invalid_review_answer(
        self,
        user_id: str,
        review_id: str,
    ) -> datetime:
        review = self.reviews.find_one({
            "review_id": review_id,
            "user_id": user_id,
            "status": "pending",
        })
        if review is None:
            raise ValueError("No pending review with that id for this user.")
        invalid_count = int(review.get("invalid_other_count", 0)) + 1
        now = utc_now()
        delay = REVIEW_SKIP_DELAY if invalid_count >= 2 else REVIEW_QUEUE_COOLDOWN
        next_prompt_at = now + delay
        self.reviews.update_one(
            {
                "review_id": review_id,
                "user_id": user_id,
                "status": "pending",
            },
            {"$set": {
                "invalid_other_count": invalid_count,
                "next_prompt_at": next_prompt_at,
            }},
        )
        return next_prompt_at

    @staticmethod
    def _review_fact_matches(
        incoming: MemorySchema,
        existing: Mapping[str, Any],
    ) -> bool:
        existing_memory = _record(existing)
        if _normalise(incoming.content) != _normalise(existing_memory.content):
            return False
        incoming_period = _period(incoming.timespan.model_dump(mode="python"))
        existing_period = _period(
            existing_memory.raw.get("timespan") or {}
        )
        return incoming_period == existing_period

    def _resolve_pending_from_exact_fact(self, incoming: MemorySchema) -> None:
        for review in self.list_pending_reviews(incoming.user_id, limit=500):
            proposed = self._review_memory_schema(review)
            target_id = review.get("target_memory_id")
            target = (
                self.memories.find_one({
                    "user_id": incoming.user_id,
                    "memory_id": target_id,
                })
                if target_id
                else self._review_memory_document(review, existing=True)
            )
            if target and self._review_fact_matches(incoming, proposed.model_dump(mode="python")):
                self.resolve_review(
                    incoming.user_id,
                    review["review_id"],
                    action="accept_newer",
                    target_memory_id=target_id,
                    resolved_by="automatic_exact_match",
                )
                continue
            if target and self._review_fact_matches(incoming, target):
                self.resolve_review(
                    incoming.user_id,
                    review["review_id"],
                    action="keep_earlier",
                    resolved_by="automatic_exact_match",
                )

    def _resolve_pending_after_correction(
        self,
        user_id: str,
        superseded_memory_id: str | None,
    ) -> None:
        if not superseded_memory_id:
            return
        reviews = self.reviews.find({
            "user_id": user_id,
            "status": "pending",
            "target_memory_id": superseded_memory_id,
        })
        for review in reviews:
            self.resolve_review(
                user_id,
                review["review_id"],
                action="reject_incoming",
                resolved_by="automatic_correction",
            )

    @staticmethod
    def _review_pair_key(review: Mapping[str, Any]) -> tuple[str, str] | None:
        incoming_id = review.get("memory_id") or (
            (review.get("memory") or {}).get("memory_id")
            if isinstance(review.get("memory"), Mapping)
            else None
        )
        target_id = review.get("target_memory_id")
        if not incoming_id or not target_id:
            return None
        return tuple(sorted((str(incoming_id), str(target_id))))

    def _jev_existing_pair_decision(
        self,
        incoming: MemorySchema,
        existing: Mapping[str, Any],
        decision: DeduplicationDecision,
    ) -> DeduplicationDecision | None:
        if self.jev is None or self._jev_disabled:
            return None
        candidate = MemoryCandidate(_record(existing), "legacy-review")
        try:
            response = self.jev.decide({
                "incoming": incoming.model_dump(mode="json"),
                "candidates": [asdict(candidate.memory)],
            })
            confidence = float(response.get("confidence", 0.0))
            if confidence < self.min_confidence:
                return None
            valid, note = self._validate_jev_response(
                response,
                decision,
                [candidate],
            )
            if not valid:
                logger.warning(
                    "JEv could not safely resolve a conflict; "
                    "the conflict remains pending for user review."
                )
                logger.debug(
                    "JEv legacy conflict decision rejected for memory_id=%s: %s",
                    incoming.memory_id,
                    note,
                )
                return None
            resolved = self._decision_from_jev(decision, response)
            if resolved.operation in {
                Operation.NEEDS_REVIEW.value,
                Operation.REVIEW.value,
                Operation.CONFLICT.value,
            }:
                return None
            return resolved
        except (JevError, AttributeError, TypeError, ValueError) as exc:
            logger.warning(
                "JEv could not safely resolve a conflict; "
                "the conflict remains pending for user review."
            )
            logger.debug(
                "JEv could not decide legacy conflict for memory_id=%s: %s",
                incoming.memory_id,
                exc,
            )
            return None

    def _resolve_legacy_review_with_jev(
        self,
        user_id: str,
        review: Mapping[str, Any],
        incoming: MemorySchema,
        existing: Mapping[str, Any],
        decision: DeduplicationDecision,
    ) -> bool:
        jev_decision = self._jev_existing_pair_decision(
            incoming,
            existing,
            decision,
        )
        if jev_decision is None:
            return False
        action_map = {
            Operation.SUPERSEDE.value: "accept_newer",
            Operation.REJECT_CANDIDATE.value: "keep_earlier",
            Operation.KEEP_BOTH.value: Operation.KEEP_BOTH.value,
            Operation.COEXIST.value: Operation.KEEP_BOTH.value,
            Operation.CREATE.value: Operation.KEEP_BOTH.value,
            Operation.UPDATE.value: "update",
            Operation.MERGE.value: "merge",
            Operation.NO_OP.value: "duplicate",
        }
        action = action_map.get(jev_decision.operation)
        if action is None:
            return False
        self.resolve_review(
            user_id,
            str(review["review_id"]),
            action=action,
            target_memory_id=jev_decision.target_memory_id,
            resolved_by="automatic_jev",
        )
        return True

    def analyze_existing_memories(self, user_id: str) -> dict[str, int]:
        """Repair old merges and queue only conflicts JEv could not resolve."""
        if not user_id.strip():
            raise ValueError("A valid user_id is required.")

        now = utc_now()
        for old_review in self.reviews.find({"user_id": user_id}):
            self._compact_review(old_review)
        reviews = list(self.reviews.find({"user_id": user_id}))
        known_pairs = {
            pair
            for review in reviews
            if (pair := self._review_pair_key(review)) is not None
        }
        for review in reviews:
            if (
                review.get("status") != "pending"
            ):
                continue
            incoming = self._review_memory_schema(review)
            existing_id = (
                review.get("existing_memory_id")
                or review.get("target_memory_id")
            )
            existing = self.memories.find_one({
                "user_id": user_id,
                "memory_id": existing_id,
            })
            if existing is not None:
                self.reviews.update_one(
                    {"review_id": review["review_id"], "user_id": user_id},
                    {"$set": {"existing_memory_id": existing_id}},
                )
                evaluation = self._evaluate(
                    incoming,
                    [MemoryCandidate(_record(existing), "pending-review")],
                )
                decision = self._decide(incoming, evaluation)
                if decision.operation in {
                    Operation.NEEDS_REVIEW.value,
                    Operation.REVIEW.value,
                    Operation.CONFLICT.value,
                }:
                    pending_review = dict(review)
                    pending_review["existing_memory_id"] = existing_id
                    self._resolve_legacy_review_with_jev(
                        user_id,
                        pending_review,
                        incoming,
                        existing,
                        decision,
                    )
        reopened = 0
        for review in reviews:
            if (
                review.get("status") != "resolved"
                or review.get("resolved_by") != "automatic_conservative"
            ):
                continue
            target_id = review.get("target_memory_id")
            existing = self.memories.find_one({
                "user_id": user_id,
                "memory_id": target_id,
            }) if target_id else None
            incoming = self._review_memory_schema(review)
            if existing is None:
                continue
            evidence = self._evaluate(
                incoming,
                [MemoryCandidate(_record(existing), "legacy-review")],
            )
            decision = self._decide(incoming, evidence)
            if decision.operation != Operation.NEEDS_REVIEW.value:
                continue
            self.reviews.update_one(
                {
                    "review_id": review["review_id"],
                    "user_id": user_id,
                    "status": "resolved",
                },
                {"$set": {
                    "status": "pending",
                    "decision": Operation.NEEDS_REVIEW.value,
                    "existing_memory_id": target_id,
                    "conflict_resolution": {
                        "action": Operation.NEEDS_REVIEW.value,
                        "explanation": decision.explanation,
                        "evidence": [
                            asdict(record) for record in decision.evidence
                        ],
                    },
                    "next_prompt_at": now,
                    "reopened_at": now,
                }},
            )
            pending_review = dict(review)
            pending_review.update({
                "status": "pending",
                "existing_memory_id": target_id,
            })
            if not self._resolve_legacy_review_with_jev(
                user_id,
                pending_review,
                incoming,
                existing,
                decision,
            ):
                reopened += 1

        active = [
            dict(document)
            for document in self.memories.find({
                "user_id": user_id,
                "status": "active",
            })
            if (document.get("validity") or {}).get("is_current", True)
        ]
        groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
        for document in active:
            for relation in document.get("relationships", []):
                if not isinstance(relation, Mapping):
                    continue
                predicate = _dedup_predicate(str(relation.get("predicate", "")))
                # Do not exclude relationships using a hardcoded multi-value
                # predicate list. JEV evaluates whether different values can
                # coexist for this predicate in their source context.
                key = (
                    _normalise_entity(str(relation.get("subject", ""))),
                    predicate,
                )
                groups.setdefault(key, []).append(document)

        created = 0
        for documents in groups.values():
            unique_documents = {
                str(document.get("memory_id")): document
                for document in documents
            }
            rows = list(unique_documents.values())
            for index, existing in enumerate(rows):
                for incoming_document in rows[index + 1:]:
                    existing_id = str(existing.get("memory_id"))
                    incoming_id = str(incoming_document.get("memory_id"))
                    pair = tuple(sorted((existing_id, incoming_id)))
                    if pair in known_pairs:
                        continue
                    incoming = MemorySchema.model_validate({
                        key: value
                        for key, value in incoming_document.items()
                        if key in MemorySchema.model_fields
                    })
                    evaluation = self._evaluate(
                        incoming,
                        [MemoryCandidate(_record(existing), "legacy-scan")],
                    )
                    decision = self._decide(incoming, evaluation)
                    if decision.operation != Operation.NEEDS_REVIEW.value:
                        continue
                    review_id = f"legacy:{incoming_id}:{existing_id}"
                    review = {
                        "review_id": review_id,
                        "user_id": user_id,
                        "memory_id": incoming_id,
                        "existing_memory_id": existing_id,
                        "status": "pending",
                        "decision": Operation.NEEDS_REVIEW.value,
                        "target_memory_id": existing_id,
                        "candidate_memory_ids": [existing_id, incoming_id],
                        "suggested_action": None,
                        "explanation": decision.explanation,
                        "confidence": decision.confidence,
                        "conflict_resolution": {
                            "action": Operation.NEEDS_REVIEW.value,
                            "explanation": decision.explanation,
                            "evidence": [
                                asdict(record)
                                for record in decision.evidence
                            ],
                        },
                        "created_at": now,
                        "next_prompt_at": now,
                    }
                    self.reviews.insert_one(review)
                    if self._resolve_legacy_review_with_jev(
                        user_id,
                        review,
                        incoming,
                        existing,
                        decision,
                    ):
                        known_pairs.add(pair)
                        continue
                    known_pairs.add(pair)
                    created += 1
        repaired = self.repair_legacy_period_merges(user_id)
        return {
            "reopened_reviews": reopened,
            "created_reviews": created,
            "repaired_merges": repaired,
        }

    def repair_legacy_period_merges(self, user_id: str) -> int:
        """Repair old same-period merges that concatenated repeated sentences."""
        repaired = 0
        documents = self.memories.find({
            "user_id": user_id,
            "status": "active",
        })
        for raw_document in documents:
            document = dict(raw_document)
            metadata = document.get("metadata") or {}
            last_deduplication = (
                metadata.get("last_deduplication")
                if isinstance(metadata, Mapping)
                else None
            )
            if not isinstance(last_deduplication, Mapping) or (
                last_deduplication.get("action") != Operation.MERGE.value
            ):
                continue

            content = str(document.get("content") or "").strip()
            sentences = [
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+", content)
                if sentence.strip()
            ]
            periods = [
                _explicit_timespan(sentence)
                for sentence in sentences
            ]
            if len(sentences) < 2 or any(period is None for period in periods):
                continue
            typed_periods = [period for period in periods if period is not None]
            skeletons = {
                _period_text_skeleton(sentence, period)
                for sentence, period in zip(sentences, typed_periods)
            }
            if len(skeletons) != 1:
                continue
            parsed_periods = [
                _period(period) for period in typed_periods
            ]
            if any(period is None for period in parsed_periods):
                continue
            sorted_periods = sorted(
                zip(parsed_periods, typed_periods),
                key=lambda item: item[0][0],
            )
            latest_end = sorted_periods[0][0][1]
            overlapping = True
            for parsed, _ in sorted_periods[1:]:
                if parsed[0] > latest_end:
                    overlapping = False
                    break
                latest_end = max(latest_end, parsed[1])
            if not overlapping:
                continue

            earliest_span = sorted_periods[0][1]
            latest_span = max(
                sorted_periods,
                key=lambda item: item[0][1],
            )[1]
            merged_span = {
                "start": earliest_span.get("start"),
                "end": latest_span.get("end"),
            }
            repaired_content = _rewrite_period_text(
                sentences[0],
                typed_periods[0],
                merged_span,
            )
            old_summary = str(document.get("summary") or "").strip()
            summary_span = _explicit_timespan(old_summary)
            repaired_summary = (
                _rewrite_period_text(
                    old_summary,
                    summary_span,
                    merged_span,
                )
                if summary_span
                else repaired_content
            )
            old_timespan = dict(document.get("timespan") or {})
            if (
                repaired_content == content
                and merged_span
                == {
                    "start": old_timespan.get("start"),
                    "end": old_timespan.get("end"),
                }
            ):
                continue

            now = utc_now()
            previous_revision = int(document.get("revision", 1))
            repaired_metadata = dict(metadata)
            repair_history = list(
                repaired_metadata.get("merge_repair_history") or []
            )
            repair_history.append({
                "revision": previous_revision,
                "content": content,
                "summary": old_summary,
                "timespan": old_timespan,
                "repaired_at": now,
            })
            repaired_metadata["merge_repair_history"] = repair_history
            document.update({
                "content": repaired_content,
                "summary": repaired_summary,
                "timespan": merged_span,
                "revision": previous_revision + 1,
                "metadata": repaired_metadata,
                "sync_status": {
                    "mongodb": {"status": "completed", "error": None},
                    "pinecone": {"status": "pending", "error": None},
                    "neo4j": {"status": "pending", "error": None},
                },
            })
            memory = MemorySchema.model_validate({
                key: value
                for key, value in document.items()
                if key in MemorySchema.model_fields
            })
            document["fingerprint"] = _fingerprint(memory).value
            self.memories.replace_one(
                {
                    "user_id": user_id,
                    "memory_id": document["memory_id"],
                },
                document,
            )
            self._queue_sync(
                user_id,
                str(document["memory_id"]),
                str(uuid.uuid4()),
            )
            repaired += 1
        return repaired

    def _commit_review_decision(
        self,
        user_id: str,
        review_id: str,
        memory: MemorySchema,
        action: str,
        target_memory_id: str | None,
        *,
        session: Any | None = None,
        review_resolution: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        operation_query = {
            "user_id": user_id,
            "idempotency_key": f"review:{review_id}",
        }
        session_options = _session_kwargs(session)
        existing_operation = self.operations.find_one(
            operation_query,
            **session_options,
        )
        if existing_operation:
            if existing_operation.get("state") == OperationState.COMPLETED.value:
                operation_result = existing_operation.get("result") or {}
                if review_resolution:
                    def mark_resolved(active_session: Any | None) -> None:
                        self.reviews.update_one(
                            {
                                "review_id": review_id,
                                "user_id": user_id,
                                "status": "pending",
                            },
                            {"$set": {
                                **dict(review_resolution),
                                "status": "resolved",
                                "resolved_at": utc_now(),
                                "resolution_result": operation_result,
                            }},
                            **_session_kwargs(active_session),
                        )

                    if session is None:
                        self._run_transaction(mark_resolved)
                    else:
                        mark_resolved(session)
                return operation_result
            if session is not None:
                raise RuntimeError(
                    "A pending review operation must be recovered before "
                    "resolving it inside another transaction."
                )
            recovered = self.recover(existing_operation["_id"], action="resume")
            return {
                "status": "recovering",
                "operation_id": existing_operation["_id"],
                "recovered": recovered.recovered,
                "reason": recovered.reason,
            }

        operation_id = str(uuid.uuid4())
        now = utc_now()

        def commit_review(active_session: Any | None) -> dict[str, Any]:
            active_options = _session_kwargs(active_session)
            self.operations.insert_one({
                "_id": operation_id,
                "user_id": user_id,
                "idempotency_key": f"review:{review_id}",
                "state": OperationState.RECEIVED.value,
                "state_history": [{
                    "state": OperationState.RECEIVED.value,
                    "at": now,
                }],
                "created_at": now,
                "updated_at": now,
            }, **active_options)
            self._set_operation_state(
                operation_id,
                OperationState.ANALYZING,
                **(
                    {"session": active_session}
                    if active_session is not None
                    else {}
                ),
            )
            decision = DeduplicationDecision(
                decision_id=str(uuid.uuid4()),
                user_id=user_id,
                operation=action,
                source_memory_ids=(target_memory_id,) if target_memory_id else (),
                target_memory_id=target_memory_id,
                explanation=f"Manually resolved review {review_id}",
                evidence=(),
                confidence=1.0,
                jev_escalated=False,
                reversible=True,
                mutation_plan=MutationPlan(
                    action,
                    (target_memory_id,) if target_memory_id else (),
                    target_memory_id,
                ),
            )
            self._set_operation_state(
                operation_id,
                OperationState.DECIDED,
                decision=asdict(decision),
                **(
                    {"session": active_session}
                    if active_session is not None
                    else {}
                ),
            )
            result = self._apply(
                memory,
                decision,
                operation_id,
                **(
                    {"session": active_session}
                    if active_session is not None
                    else {}
                ),
            )
            self.operations.update_one(
                {"_id": operation_id},
                {"$set": {"result": result}},
                **active_options,
            )
            if action == Operation.NO_OP.value:
                self._finish_operation(
                    operation_id,
                    **(
                        {"session": active_session}
                        if active_session is not None
                        else {}
                    ),
                )
            else:
                self._set_operation_state(
                    operation_id,
                    OperationState.SYNC_PENDING,
                    **(
                        {"session": active_session}
                        if active_session is not None
                        else {}
                    ),
                )
                self._complete_if_synchronized(
                    operation_id,
                    **(
                        {"session": active_session}
                        if active_session is not None
                        else {}
                    ),
                )
            if review_resolution:
                updated = self.reviews.update_one(
                    {
                        "review_id": review_id,
                        "user_id": user_id,
                        "status": "pending",
                    },
                    {"$set": {
                        **dict(review_resolution),
                        "status": "resolved",
                        "resolved_at": utc_now(),
                        "resolution_result": result,
                    }},
                    **active_options,
                )
                if getattr(updated, "matched_count", 1) == 0:
                    raise ValueError(
                        "The review was resolved by another request."
                    )
            return {
                "status": "processed",
                "result": result,
                "operation_id": operation_id,
            }

        try:
            if session is None:
                return self._run_transaction(commit_review)
            return commit_review(session)
        except DuplicateKeyError:
            if session is not None:
                raise
            existing_operation = self.operations.find_one(operation_query)
            if existing_operation is None:
                raise
            if existing_operation.get("state") == OperationState.COMPLETED.value:
                return existing_operation.get("result") or {}
            recovered = self.recover(existing_operation["_id"], action="resume")
            return {
                "status": "recovering",
                "operation_id": existing_operation["_id"],
                "recovered": recovered.recovered,
                "reason": recovered.reason,
            }
        except Exception as exc:
            operation = self.operations.find_one({"_id": operation_id})
            if operation is not None:
                self._finish_operation(operation_id, error=repr(exc))
            raise

    def _resolve_review_neither(
        self,
        user_id: str,
        review: Mapping[str, Any],
        *,
        resolved_by: str,
        corrected_memory_id: str | None,
    ) -> dict[str, Any]:
        proposed = self._review_memory_schema(review)
        memory_ids = list(dict.fromkeys(
            memory_id
            for memory_id in (
                review.get("target_memory_id"),
                proposed.memory_id,
            )
            if memory_id
        ))

        def resolve_all(session: Any | None) -> dict[str, Any]:
            session_options = _session_kwargs(session)
            results = []
            changed_memory_ids = []
            for memory_id in memory_ids:
                current = self.memories.find_one(
                    {
                        "user_id": user_id,
                        "memory_id": memory_id,
                    },
                    **session_options,
                )
                if current is None or (
                    (current.get("validity") or {}).get("is_current") is False
                ):
                    continue
                results.append(self._commit_review_decision(
                    user_id,
                    f"{review['review_id']}:neither:{memory_id}",
                    proposed,
                    Operation.REJECT_CANDIDATE.value,
                    str(memory_id),
                    session=session,
                ))
                changed_memory_ids.append(str(memory_id))
            result = {
                "status": "resolved",
                "action": "neither_correct",
                "corrected_memory_id": corrected_memory_id,
                "deactivated_memory_ids": changed_memory_ids,
                "mutations": results,
            }
            updated = self.reviews.update_one(
                {
                    "review_id": review["review_id"],
                    "user_id": user_id,
                    "status": "pending",
                },
                {"$set": {
                    "status": "resolved",
                    "resolved_by": resolved_by,
                    "action": "neither_correct",
                    "corrected_memory_id": corrected_memory_id,
                    "resolved_at": utc_now(),
                    "resolution_result": result,
                }},
                **session_options,
            )
            if getattr(updated, "matched_count", 1) == 0:
                raise ValueError("The review was resolved by another request.")
            return result

        return self._run_transaction(resolve_all)

    def resolve_review(
        self,
        user_id: str,
        review_id: str,
        *,
        action: str,
        target_memory_id: str | None = None,
        resolved_by: str = "human",
        corrected_memory_id: str | None = None,
    ) -> dict[str, Any]:
        review = self.reviews.find_one({"review_id": review_id, "user_id": user_id, "status": "pending"})
        if not review:
            raise ValueError("No pending review with that id for this user.")
        if action == "neither_correct":
            if corrected_memory_id and self.memories.find_one({
                "user_id": user_id,
                "memory_id": corrected_memory_id,
            }) is None:
                raise ValueError("The corrected memory does not exist.")
            return self._resolve_review_neither(
                user_id,
                review,
                resolved_by=resolved_by,
                corrected_memory_id=corrected_memory_id,
            )
        action_map = {
            "new": Operation.CREATE.value,
            "keep_earlier": Operation.REJECT_CANDIDATE.value,
            "accept_newer": Operation.SUPERSEDE.value,
            "reject_incoming": Operation.REJECT_CANDIDATE.value,
            "duplicate": Operation.NO_OP.value,
            "update": Operation.UPDATE.value,
            "merge": Operation.MERGE.value,
            "supersede": Operation.SUPERSEDE.value,
        }
        if action == Operation.KEEP_BOTH.value:
            result = {
                "status": "resolved",
                "action": Operation.KEEP_BOTH.value,
                "memory_id": (
                    review.get("memory_id")
                    or self._review_memory_schema(review).memory_id
                ),
            }

            def resolve_keep_both(session: Any | None) -> None:
                updated = self.reviews.update_one(
                    {
                        "review_id": review_id,
                        "user_id": user_id,
                        "status": "pending",
                    },
                    {"$set": {
                        "status": "resolved",
                        "resolved_by": resolved_by,
                        "action": action,
                        "decision": action,
                        "resolved_at": utc_now(),
                        "resolution_result": result,
                    }},
                    **_session_kwargs(session),
                )
                if getattr(updated, "matched_count", 1) == 0:
                    raise ValueError("The review was resolved by another request.")

            self._run_transaction(resolve_keep_both)
            return result
        if action not in action_map:
            raise ValueError("Unsupported review action.")
        memory = self._review_memory_schema(review)
        resolved_target = target_memory_id
        if action in {"keep_earlier", "reject_incoming"}:
            resolved_target = memory.memory_id
        elif action == "accept_newer":
            resolved_target = (
                target_memory_id or review.get("target_memory_id")
            )
        if action in {"update", "merge", "supersede", "accept_newer"}:
            if not resolved_target:
                raise ValueError(f"{action} requires target_memory_id.")
            if not self.memories.find_one({
                "user_id": user_id,
                "memory_id": resolved_target,
            }):
                raise ValueError("The selected target memory does not exist.")
        resolved_action = action_map[action]
        result = self._commit_review_decision(
            user_id,
            review_id,
            memory,
            resolved_action,
            resolved_target
            if action in {
                "update",
                "merge",
                "supersede",
                "accept_newer",
                "duplicate",
                "keep_earlier",
                "reject_incoming",
            }
            else None,
            review_resolution={
                "resolved_by": resolved_by,
                "action": action,
                "target_memory_id": (
                    target_memory_id or review.get("target_memory_id")
                ),
            },
        )
        if result.get("status") == "recovering":
            return result
        return {
            "status": "resolved",
            "action": action,
            "target_memory_id": target_memory_id or review.get(
                "target_memory_id"
            ),
            "result": result,
        }

    @staticmethod
    def _recovery_snapshot_matches(
        current: Mapping[str, Any],
        expected: Mapping[str, Any],
    ) -> bool:
        return (
            {key: value for key, value in current.items() if key != "_id"}
            == {key: value for key, value in expected.items() if key != "_id"}
        )

    @staticmethod
    def _recovery_operation_marker(
        document: Mapping[str, Any],
        operation_id: str,
    ) -> bool:
        metadata = document.get("metadata")
        if not isinstance(metadata, Mapping):
            return False
        return any(
            isinstance(metadata.get(key), Mapping)
            and metadata[key].get("operation_id") == operation_id
            for key in (
                "last_deduplication",
                "last_dedup",
                "superseded",
                "review_resolution",
                "recovery_rollback",
            )
        )

    def _recovery_conflict(
        self,
        operation_id: str,
        action: str,
        memory_id: str,
        reason: str,
        *,
        session: Any | None,
    ) -> RecoveryResult:
        details = {
            "memory_id": memory_id,
            "reason": reason,
            "at": utc_now(),
        }
        operation = self.operations.find_one(
            {"_id": operation_id},
            **_session_kwargs(session),
        )
        if operation and operation.get("state") not in {
            OperationState.COMPLETED.value,
            OperationState.RESTORED.value,
        }:
            self._set_operation_state(
                operation_id,
                OperationState.RECOVERY_REQUIRED,
                session=session,
                recovery_action=action,
                recovery_conflict=details,
                error=reason,
            )
        elif operation:
            self.operations.update_one(
                {"_id": operation_id, "state": operation["state"]},
                {"$set": {
                    "recovery_action": action,
                    "recovery_conflict": details,
                    "error": reason,
                    "updated_at": utc_now(),
                }},
                **_session_kwargs(session),
            )
        self.journals.update_one(
            {"operation_id": operation_id},
            {"$set": {
                "recovery_action": action,
                "recovery_conflict": details,
                "error": reason,
            }},
            **_session_kwargs(session),
        )
        return RecoveryResult(operation_id, action, False, reason)

    def recover(self, operation_id: str, *, action: str = "resume") -> RecoveryResult:
        if action not in {"resume", "rollback", "reconcile"}:
            raise ValueError("Unsupported recovery action.")
        return self._run_transaction(
            lambda session: self._recover_in_transaction(
                operation_id,
                action,
                session=session,
            )
        )

    def _recover_in_transaction(
        self,
        operation_id: str,
        action: str,
        *,
        session: Any | None,
    ) -> RecoveryResult:
        session_options = _session_kwargs(session)
        operation = self.operations.find_one({"_id": operation_id}, **session_options)
        if not operation:
            raise ValueError("Unknown operation.")
        if (
            operation.get("state") == OperationState.COMPLETED.value
            and action != "rollback"
        ):
            return RecoveryResult(
                operation_id, action, True, "operation was already completed",
            )
        if (
            operation.get("state") == OperationState.RESTORED.value
            and action == "rollback"
        ):
            return RecoveryResult(
                operation_id, action, True, "operation was already rolled back",
            )
        journal = self.journals.find_one(
            {"operation_id": operation_id},
            **session_options,
        )
        if journal is None:
            if action == "rollback":
                self._set_operation_state(
                    operation_id,
                    OperationState.RESTORED,
                    session=session,
                    recovery_action=action,
                    recovered_at=utc_now(),
                )
                return RecoveryResult(
                    operation_id, action, True,
                    "no mutation journal existed; no memory writes were recorded",
                )
            return RecoveryResult(
                operation_id, action, False,
                "cannot resume or reconcile without a mutation journal",
            )

        user_id = journal["user_id"]
        changed_ids = list(journal.get("changed_memory_ids") or [])
        originals = {
            str(row["memory_id"]): row
            for row in journal.get("originals", [])
        }
        if action == "rollback":
            for memory_id, original in originals.items():
                current = self.memories.find_one(
                    {"user_id": user_id, "memory_id": memory_id},
                    **session_options,
                )
                if current is None:
                    return self._recovery_conflict(
                        operation_id, action, memory_id,
                        "original memory is missing; rollback will not recreate it",
                        session=session,
                    )
                rollback_marker = (current.get("metadata") or {}).get(
                    "recovery_rollback"
                )
                if (
                    isinstance(rollback_marker, Mapping)
                    and rollback_marker.get("operation_id") == operation_id
                ):
                    continue
                if self._recovery_snapshot_matches(current, original):
                    continue
                if (
                    not self._recovery_operation_marker(current, operation_id)
                    or int(current.get("revision") or 1)
                    != int(original.get("revision") or 1) + 1
                ):
                    return self._recovery_conflict(
                        operation_id, action, memory_id,
                        "memory changed after the journaled mutation; rollback refused",
                        session=session,
                    )
                restored = dict(original)
                restored["revision"] = int(current.get("revision") or 1) + 1
                restored_metadata = dict(original.get("metadata") or {})
                restored_metadata["recovery_rollback"] = {
                    "operation_id": operation_id,
                    "at": utc_now(),
                }
                restored["metadata"] = restored_metadata
                restored["sync_status"] = {
                    "mongodb": {"status": "completed", "error": None},
                    "pinecone": {"status": "pending", "error": None},
                    "neo4j": {"status": "pending", "error": None},
                }
                result = self.memories.replace_one(
                    {
                        "user_id": user_id,
                        "memory_id": memory_id,
                        "revision": current.get("revision"),
                    },
                    restored,
                    **session_options,
                )
                if getattr(result, "matched_count", 1) == 0:
                    return self._recovery_conflict(
                        operation_id, action, memory_id,
                        "memory revision changed during rollback; retry recovery",
                        session=session,
                    )
            for memory_id in journal.get("created_memory_ids", []):
                memory_id = str(memory_id)
                if memory_id in originals:
                    continue
                current = self.memories.find_one(
                    {"user_id": user_id, "memory_id": memory_id},
                    **session_options,
                )
                if current is None:
                    continue
                if not self._recovery_operation_marker(current, operation_id):
                    return self._recovery_conflict(
                        operation_id, action, memory_id,
                        "created memory no longer belongs to this operation; deletion refused",
                        session=session,
                    )
                deleted = self.memories.delete_one(
                    {
                        "user_id": user_id,
                        "memory_id": memory_id,
                        "revision": current.get("revision"),
                    },
                    **session_options,
                )
                if getattr(deleted, "deleted_count", 1) == 0:
                    return self._recovery_conflict(
                        operation_id, action, memory_id,
                        "memory changed during rollback; retry recovery",
                        session=session,
                    )
            for memory_id in changed_ids:
                current = self.memories.find_one(
                    {"user_id": user_id, "memory_id": memory_id},
                    **session_options,
                )
                self._queue_sync(
                    user_id,
                    memory_id,
                    operation_id,
                    operation=(
                        "upsert"
                        if current and current.get("status") == "active"
                        else "delete"
                    ),
                    session=session,
                )
            self._set_operation_state(
                operation_id,
                OperationState.RESTORED,
                session=session,
                recovery_action=action,
                recovered_at=utc_now(),
                error=None,
            )
            self.journals.update_one(
                {"operation_id": operation_id},
                {"$set": {
                    "recovery_action": action,
                    "recovered_at": utc_now(),
                    "recovery_conflict": None,
                    "error": None,
                }},
                **session_options,
            )
            return RecoveryResult(
                operation_id, action, True,
                "original snapshots restored and downstream reconciliation queued",
            )

        desired_documents = list(journal.get("desired_documents") or [])
        if not desired_documents:
            if action == "reconcile":
                if not changed_ids:
                    changed_ids = list(dict.fromkeys(
                        row.get("memory_id")
                        for row in self.outbox.find(
                            {"operation_id": operation_id},
                            **session_options,
                        )
                        if row.get("memory_id")
                    ))
                desired_documents = [
                    memory for memory in (
                        self.memories.find_one(
                            {"user_id": user_id, "memory_id": memory_id},
                            **session_options,
                        )
                        for memory_id in changed_ids
                    )
                    if memory
                ]
            if not desired_documents:
                return RecoveryResult(
                    operation_id, action, False,
                    "journal has no committed snapshot; use rollback instead",
                )
        desired_ids = {str(document["memory_id"]) for document in desired_documents}
        created_ids = {str(value) for value in journal.get("created_memory_ids", [])}
        for document in desired_documents:
            memory_id = str(document["memory_id"])
            current = self.memories.find_one(
                {"user_id": user_id, "memory_id": memory_id},
                **session_options,
            )
            if current is not None:
                if self._recovery_snapshot_matches(current, document):
                    continue
                if (
                    self._recovery_operation_marker(current, operation_id)
                    and int(current.get("revision") or 1)
                    == int(document.get("revision") or 1)
                ):
                    continue
                original = originals.get(memory_id)
                if original is None:
                    return self._recovery_conflict(
                        operation_id, action, memory_id,
                        "memory ID exists but is not part of this operation; overwrite refused",
                        session=session,
                    )
                if (
                    int(current.get("revision") or 1)
                    != int(original.get("revision") or 1)
                    or not self._recovery_snapshot_matches(current, original)
                ):
                    return self._recovery_conflict(
                        operation_id, action, memory_id,
                        "memory has a newer or different revision; replay refused",
                        session=session,
                    )
                result = self.memories.replace_one(
                    {
                        "user_id": user_id,
                        "memory_id": memory_id,
                        "revision": original.get("revision"),
                    },
                    document,
                    **session_options,
                )
                if getattr(result, "matched_count", 1) == 0:
                    return self._recovery_conflict(
                        operation_id, action, memory_id,
                        "memory revision changed during replay; retry recovery",
                        session=session,
                    )
                continue
            if memory_id in originals or memory_id not in created_ids:
                return self._recovery_conflict(
                    operation_id, action, memory_id,
                    "journaled memory is missing and cannot be safely recreated",
                    session=session,
                )
            self.memories.insert_one(document, **session_options)

        for memory_id in created_ids - desired_ids:
            current = self.memories.find_one(
                {"user_id": user_id, "memory_id": memory_id},
                **session_options,
            )
            if current is None:
                continue
            if not self._recovery_operation_marker(current, operation_id):
                return self._recovery_conflict(
                    operation_id, action, memory_id,
                    "unexpected created memory belongs to another write; deletion refused",
                    session=session,
                )
            self.memories.delete_one(
                {
                    "user_id": user_id,
                    "memory_id": memory_id,
                    "revision": current.get("revision"),
                },
                **session_options,
            )
        current_state = operation.get("state")
        if current_state != OperationState.COMMITTING.value:
            self._set_operation_state(
                operation_id,
                OperationState.RECOVERY_REQUIRED,
                session=session,
                recovery_action=action,
            )
            self._set_operation_state(
                operation_id,
                OperationState.COMMITTING,
                session=session,
            )
        for memory_id in changed_ids or sorted(desired_ids):
            current = self.memories.find_one(
                {"user_id": user_id, "memory_id": memory_id},
                **session_options,
            )
            self._queue_sync(
                user_id,
                memory_id,
                operation_id,
                operation=(
                    "upsert"
                    if current and current.get("status") == "active"
                    else "delete"
                ),
                session=session,
            )
        current_operation = self.operations.find_one(
            {"_id": operation_id},
            **session_options,
        )
        if current_operation["state"] == OperationState.COMMITTING.value:
            self._set_operation_state(
                operation_id,
                OperationState.SYNC_PENDING,
                session=session,
            )
        self.journals.update_one(
            {"operation_id": operation_id},
            {"$set": {
                "recovery_action": action,
                "recovered_at": utc_now(),
                "recovery_conflict": None,
                "error": None,
            }},
            **session_options,
        )
        completed = self._complete_if_synchronized(
            operation_id,
            session=session,
        )
        return RecoveryResult(
            operation_id,
            action,
            True,
            "desired MongoDB state replayed; downstream sync "
            + ("completed" if completed else "queued"),
        )

    def recover_incomplete_operations(
        self,
        *,
        stale_after_seconds: int = 300,
    ) -> dict[str, int]:
        if stale_after_seconds < 0:
            raise ValueError("stale_after_seconds cannot be negative.")
        cutoff = utc_now() - timedelta(seconds=stale_after_seconds)
        stale_states = [
            OperationState.RECEIVED.value,
            OperationState.ANALYZING.value,
            OperationState.DECIDED.value,
            OperationState.PREPARED.value,
            OperationState.COMMITTING.value,
            OperationState.SYNC_PENDING.value,
            OperationState.RECOVERY_REQUIRED.value,
        ]
        operations = list(self.operations.find({
            "state": {"$in": stale_states},
            "updated_at": {"$lt": cutoff},
        }))
        recovered = 0
        failed = 0
        for operation in operations:
            journal = self.journals.find_one({
                "operation_id": operation["_id"],
            })
            recovery_action = (
                "resume"
                if journal and journal.get("desired_documents")
                else (
                    "reconcile"
                    if operation.get("state") == OperationState.SYNC_PENDING.value
                    or self.outbox.find_one({
                        "operation_id": operation["_id"],
                    })
                    else "rollback"
                )
            )
            try:
                result = self.recover(operation["_id"], action=recovery_action)
                if result.recovered:
                    recovered += 1
                else:
                    failed += 1
            except Exception:
                failed += 1
                logger.exception(
                    "Automatic operation recovery failed operation_id=%s",
                    operation["_id"],
                )
        return {"recovered": recovered, "failed": failed}

    def list_memories(
        self,
        user_id: str,
        *,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if not user_id.strip():
            raise ValueError("user_id cannot be empty.")
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        query: dict[str, Any] = {"user_id": user_id}
        query["status"] = {"$ne": "archived"}
        return list(
            self.memories.find(query).sort("updated_at", -1).limit(limit)
        )

    def reconcile(self, user_id: str, memory_id: str | None = None) -> dict[str, Any]:
        query = {"user_id": user_id}
        if memory_id:
            query["memory_id"] = memory_id
        rows = list(self.outbox.find(query))
        pending = sum(1 for row in rows if any(row.get(target, {}).get("status") != "completed" for target in self.sync_targets if self.sync_targets[target]))
        return {"user_id": user_id, "rows": len(rows), "pending": pending}

    def reindex_all(self, user_id: str | None = None) -> int:
        """Queue every MongoDB memory for idempotent downstream reconciliation."""
        query: dict[str, Any] = {}
        if user_id is not None:
            if not user_id.strip():
                raise ValueError("user_id cannot be empty.")
            query["user_id"] = user_id

        queued = 0
        for memory in self.memories.find(query):
            owner = memory.get("user_id")
            memory_id = memory.get("memory_id")
            if not isinstance(owner, str) or not isinstance(memory_id, str):
                logger.warning("Skipping malformed memory during reindex")
                continue
            now = utc_now()
            operation = (
                "upsert"
                if memory.get("status", "active") in {"active", "superseded"}
                else "delete"
            )
            self.outbox.update_one(
                {"user_id": owner, "memory_id": memory_id},
                {
                    "$set": {
                        "user_id": owner,
                        "memory_id": memory_id,
                        "operation": operation,
                        "updated_at": now,
                        "pinecone.status": "pending",
                        "pinecone.attempts": 0,
                        "pinecone.error": None,
                        "pinecone.locked_until": None,
                        "pinecone.next_attempt_at": None,
                        "neo4j.status": "pending",
                        "neo4j.attempts": 0,
                        "neo4j.error": None,
                        "neo4j.locked_until": None,
                        "neo4j.next_attempt_at": None,
                    },
                    "$setOnInsert": {"created_at": now},
                    "$inc": {"version": 1},
                },
                upsert=True,
            )
            queued += 1
        return queued

