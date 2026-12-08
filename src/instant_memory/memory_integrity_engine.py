
"""Evidence-driven integrity checks and safe repairs for extracted memories."""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .deduplication_engine import normalize_relationship_predicate


@dataclass(frozen=True)
class EvidenceRule:
    """A deterministic rule for extracting an explicit relationship."""

    name: str
    memory_types: tuple[str, ...]
    patterns: tuple[str, ...]
    subject: str
    subject_type: str
    predicate: str
    min_value: int | None = None
    max_value: int | None = None


@dataclass
class IntegrityResult:
    memory: dict[str, Any]
    issues: list[dict[str, Any]] = field(default_factory=list)
    repairs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_blocking_issues(self) -> bool:
        return any(
            issue["severity"] == "blocking"
            for issue in self.issues
        )

    @property
    def status(self) -> str:
        if self.has_blocking_issues:
            return "invalid"
        if self.repairs:
            return "repaired"
        if self.issues:
            return "valid_with_warnings"
        return "clean"


class MemoryIntegrityEngine:
    """
    Checks extracted memory structure and applies only evidence-backed repairs.

    This engine runs before MemoryFactory. MemoryFactory remains responsible
    for final Pydantic schema validation and ingestion validation.
    """

    VERSION = "1.0"

    EVIDENCE_RULES = (
        EvidenceRule(
            name="explicit_user_age",
            memory_types=("personal",),
            patterns=(
                r"\bmy\s+age\s+is\s+(?P<value>\d{1,3})\b",
                r"\bi\s+am\s+(?P<value>\d{1,3})\s+years?\s+old\b",
                r"\bi['’]m\s+(?P<value>\d{1,3})\s+years?\s+old\b",
                r"\bthe\s+user\s+is\s+(?P<value>\d{1,3})\s+years?\s+old\b",
            ),
            subject="User",
            subject_type="Person",
            predicate="HAS_AGE",
            min_value=0,
            max_value=130,
        ),
    )

    def process(
        self,
        memory: dict[str, Any],
        *,
        speaker: str,
        evidence: str | None = None,
    ) -> IntegrityResult:
        if not isinstance(memory, dict):
            raise TypeError("MemoryIntegrityEngine expects a dictionary.")

        if speaker not in {"user", "assistant", "system"}:
            raise ValueError("speaker must be user, assistant, or system.")

        document = deepcopy(memory)
        issues: list[dict[str, Any]] = []
        repairs: list[dict[str, Any]] = []

        source = document.get("source")
        if source is None:
            source = {}
            document["source"] = source

        if not isinstance(source, dict):
            issues.append(self._issue(
                "invalid_source",
                "source must be an object.",
                "source",
                "blocking",
            ))
            source = {}

        original_evidence = (
            evidence
            if isinstance(evidence, str) and evidence.strip()
            else source.get("evidence")
        )
        original_evidence = (
            original_evidence
            if isinstance(original_evidence, str)
            else ""
        )

        entities = document.setdefault("entities", [])
        relationships = document.setdefault("relationships", [])

        if not isinstance(entities, list):
            issues.append(self._issue(
                "invalid_entities",
                "entities must be a list.",
                "entities",
                "blocking",
            ))
            entities = None

        if not isinstance(relationships, list):
            issues.append(self._issue(
                "invalid_relationships",
                "relationships must be a list.",
                "relationships",
                "blocking",
            ))
            relationships = None

        metadata = document.setdefault("metadata", {})
        if not isinstance(metadata, dict):
            issues.append(self._issue(
                "invalid_metadata",
                "metadata must be an object.",
                "metadata",
                "blocking",
            ))
            metadata = None

        if entities is not None:
            self._inspect_entities(entities, issues, repairs)

        if relationships is not None:
            self._inspect_relationships(relationships, issues, repairs)

        if (
            entities is not None
            and relationships is not None
            and original_evidence
        ):
            self._apply_evidence_rules(
                document,
                entities,
                relationships,
                speaker,
                original_evidence,
                repairs,
            )

            self._deduplicate_entities(entities, repairs)
            self._deduplicate_relationships(relationships, repairs)

            self._check_relationship_subjects(
                entities,
                relationships,
                issues,
            )

        if metadata is not None:
            metadata["integrity_report"] = {
                "engine_version": self.VERSION,
                "status": (
                    "invalid"
                    if any(
                        issue["severity"] == "blocking"
                        for issue in issues
                    )
                    else "repaired"
                    if repairs
                    else "valid_with_warnings"
                    if issues
                    else "clean"
                ),
                "issues": deepcopy(issues),
                "repairs": deepcopy(repairs),
            }

        return IntegrityResult(
            memory=document,
            issues=issues,
            repairs=repairs,
        )

    def _inspect_entities(
        self,
        entities: list[Any],
        issues: list[dict[str, Any]],
        repairs: list[dict[str, Any]],
    ) -> None:
        for index, entity in enumerate(entities):
            if not isinstance(entity, dict):
                issues.append(self._issue(
                    "invalid_entity",
                    "Entity entries must be objects.",
                    f"entities[{index}]",
                    "blocking",
                ))
                continue

            name = entity.get("name")
            entity_type = entity.get("type")

            if not isinstance(name, str) or not name.strip():
                issues.append(self._issue(
                    "invalid_entity_name",
                    "Entity name must be a non-empty string.",
                    f"entities[{index}].name",
                    "blocking",
                ))

            if not isinstance(entity_type, str) or not entity_type.strip():
                issues.append(self._issue(
                    "invalid_entity_type",
                    "Entity type must be a non-empty string.",
                    f"entities[{index}].type",
                    "blocking",
                ))

        self._deduplicate_entities(entities, repairs)

    def _inspect_relationships(
        self,
        relationships: list[Any],
        issues: list[dict[str, Any]],
        repairs: list[dict[str, Any]],
    ) -> None:
        for index, relationship in enumerate(relationships):
            if not isinstance(relationship, dict):
                issues.append(self._issue(
                    "invalid_relationship",
                    "Relationship entries must be objects.",
                    f"relationships[{index}]",
                    "blocking",
                ))
                continue

            for field_name in ("subject", "predicate", "object"):
                value = relationship.get(field_name)
                if not isinstance(value, str) or not value.strip():
                    issues.append(self._issue(
                        f"invalid_relationship_{field_name}",
                        f"Relationship {field_name} must be a non-empty string.",
                        f"relationships[{index}].{field_name}",
                        "blocking",
                    ))

            predicate = relationship.get("predicate")
            if isinstance(predicate, str) and predicate.strip():
                normalized = normalize_relationship_predicate(predicate)
                if normalized != predicate:
                    before = predicate
                    relationship["predicate"] = normalized
                    repairs.append(self._repair(
                        "normalize_relationship_predicate",
                        f"relationships[{index}].predicate",
                        before,
                        normalized,
                        "Converted the predicate to its canonical form.",
                        "",
                    ))

        self._deduplicate_relationships(relationships, repairs)

    def _apply_evidence_rules(
        self,
        document: dict[str, Any],
        entities: list[dict[str, Any]],
        relationships: list[dict[str, Any]],
        speaker: str,
        evidence: str,
        repairs: list[dict[str, Any]],
    ) -> None:
        memory_type = document.get("memory_type")

        for rule in self.EVIDENCE_RULES:
            if memory_type not in rule.memory_types:
                continue

            if rule.subject == "User" and speaker != "user":
                continue

            match = None
            for pattern in rule.patterns:
                match = re.search(pattern, evidence, flags=re.IGNORECASE)
                if match:
                    break

            if not match:
                continue

            raw_value = match.group("value")

            try:
                numeric_value = int(raw_value)
            except (TypeError, ValueError):
                continue

            if (
                rule.min_value is not None
                and numeric_value < rule.min_value
            ):
                continue

            if (
                rule.max_value is not None
                and numeric_value > rule.max_value
            ):
                continue

            expected_object = str(numeric_value)
            expected_subject = rule.subject
            expected_predicate = normalize_relationship_predicate(
                rule.predicate
            )

            matching_indexes = [
                index
                for index, relationship in enumerate(relationships)
                if isinstance(relationship, dict)
                and normalize_relationship_predicate(
                    str(relationship.get("predicate", ""))
                ) == expected_predicate
                and self._normalize(
                    str(relationship.get("subject", ""))
                ) in {"user", "the user", "i", "me"}
            ]

            expected_relationship = {
                "subject": expected_subject,
                "predicate": expected_predicate,
                "object": expected_object,
            }

            if matching_indexes:
                first_index = matching_indexes[0]
                before = deepcopy(relationships[first_index])

                relationships[first_index] = expected_relationship

                if before != expected_relationship:
                    repairs.append(self._repair(
                        rule.name,
                        f"relationships[{first_index}]",
                        before,
                        expected_relationship,
                        "The original input explicitly states this value.",
                        evidence,
                    ))

                for index in reversed(matching_indexes[1:]):
                    removed = relationships.pop(index)
                    repairs.append(self._repair(
                        "remove_duplicate_evidence_relationship",
                        f"relationships[{index}]",
                        removed,
                        None,
                        "Removed a duplicate relationship for the same fact.",
                        evidence,
                    ))
            else:
                relationships.append(expected_relationship)
                repairs.append(self._repair(
                    rule.name,
                    "relationships",
                    None,
                    expected_relationship,
                    "Added a relationship explicitly supported by the original input.",
                    evidence,
                ))

            user_entity = next(
                (
                    entity for entity in entities
                    if isinstance(entity, dict)
                    and self._normalize(str(entity.get("name", ""))) == "user"
                ),
                None,
            )

            if user_entity is None:
                new_entity = {
                    "name": rule.subject,
                    "type": rule.subject_type,
                }
                entities.append(new_entity)
                repairs.append(self._repair(
                    "add_relationship_subject_entity",
                    "entities",
                    None,
                    new_entity,
                    "Added the subject entity required by the explicit relationship.",
                    evidence,
                ))
            elif user_entity.get("type") != rule.subject_type:
                before = user_entity.get("type")
                user_entity["type"] = rule.subject_type
                repairs.append(self._repair(
                    "correct_relationship_subject_entity_type",
                    "entities",
                    before,
                    rule.subject_type,
                    "The explicit first-person statement identifies the subject as the user.",
                    evidence,
                ))

    def _deduplicate_entities(
        self,
        entities: list[Any],
        repairs: list[dict[str, Any]],
    ) -> None:
        seen: set[tuple[str, str]] = set()
        unique: list[Any] = []

        for entity in entities:
            if not isinstance(entity, dict):
                unique.append(entity)
                continue

            name = entity.get("name")
            entity_type = entity.get("type")

            if not isinstance(name, str) or not isinstance(entity_type, str):
                unique.append(entity)
                continue

            key = (self._normalize(name), self._normalize(entity_type))
            if key in seen:
                repairs.append(self._repair(
                    "remove_duplicate_entity",
                    "entities",
                    entity,
                    None,
                    "Removed an exact normalized duplicate entity.",
                    "",
                ))
                continue

            seen.add(key)
            unique.append(entity)

        entities[:] = unique

    def _deduplicate_relationships(
        self,
        relationships: list[Any],
        repairs: list[dict[str, Any]],
    ) -> None:
        seen: set[tuple[str, str, str]] = set()
        unique: list[Any] = []

        for relationship in relationships:
            if not isinstance(relationship, dict):
                unique.append(relationship)
                continue

            subject = relationship.get("subject")
            predicate = relationship.get("predicate")
            obj = relationship.get("object")

            if not all(isinstance(value, str) for value in (
                subject, predicate, obj
            )):
                unique.append(relationship)
                continue

            key = (
                self._normalize(subject),
                normalize_relationship_predicate(predicate),
                self._normalize(obj),
            )

            if key in seen:
                repairs.append(self._repair(
                    "remove_duplicate_relationship",
                    "relationships",
                    relationship,
                    None,
                    "Removed an exact normalized duplicate relationship.",
                    "",
                ))
                continue

            seen.add(key)
            unique.append(relationship)

        relationships[:] = unique

    def _check_relationship_subjects(
        self,
        entities: list[Any],
        relationships: list[Any],
        issues: list[dict[str, Any]],
    ) -> None:
        entity_names = {
            self._normalize(str(entity.get("name", "")))
            for entity in entities
            if isinstance(entity, dict)
            and isinstance(entity.get("name"), str)
        }

        for index, relationship in enumerate(relationships):
            if not isinstance(relationship, dict):
                continue

            subject = relationship.get("subject")
            if not isinstance(subject, str) or not subject.strip():
                continue

            if self._normalize(subject) not in entity_names:
                issues.append(self._issue(
                    "relationship_subject_missing_entity",
                    "Relationship subject is not represented in entities.",
                    f"relationships[{index}].subject",
                    "warning",
                ))

    @staticmethod
    def _normalize(value: str) -> str:
        return " ".join(value.casefold().split())

    @staticmethod
    def _issue(
        code: str,
        message: str,
        path: str,
        severity: str,
    ) -> dict[str, Any]:
        return {
            "code": code,
            "message": message,
            "path": path,
            "severity": severity,
        }

    @staticmethod
    def _repair(
        rule: str,
        path: str,
        before: Any,
        after: Any,
        reason: str,
        evidence: str,
    ) -> dict[str, Any]:
        return {
            "rule": rule,
            "path": path,
            "before": deepcopy(before),
            "after": deepcopy(after),
            "reason": reason,
            "evidence": evidence,
        }
