"""Evidence-driven structural and semantic checks for extracted memories.

Repairs are intentionally conservative: an endpoint or relationship is added
only when the original input explicitly supports it. Ambiguous structures are
reported, never silently guessed.
"""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .deduplication_engine import normalize_relationship_predicate


@dataclass(frozen=True)
class EvidenceRule:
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
        return any(issue["severity"] == "blocking" for issue in self.issues)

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
    """Validate entity/relationship integrity and typed-memory invariants."""

    VERSION = "3.1"

    def __init__(
        self,
        relationship_verifier: Callable[
            [str, str, str, list[dict[str, Any]]], list[dict[str, Any]]
        ] | None = None,
        relationship_discoverer: Callable[
            [str, str, str, list[dict[str, Any]], list[dict[str, Any]]],
            list[dict[str, Any]],
        ] | None = None,
        entity_discoverer: Callable[
            [str, str, str, list[dict[str, Any]]], list[dict[str, Any]]
        ] | None = None,
    ) -> None:
        self._relationship_verifier = relationship_verifier
        self._relationship_discoverer = relationship_discoverer
        self._entity_discoverer = entity_discoverer

    # These patterns cover deterministic, high-precision statements. They are
    # not intended to replace the extractor or infer arbitrary relationships.
    _USER_RULES = (
        EvidenceRule(
            "explicit_user_name", ("personal",),
            (
                r"\bmy\s+name\s+is\s+(?P<value>[A-Z][A-Za-z .'-]{0,50}?)(?=[,.!?;]|$)",
                r"\bthe\s+user['’]s\s+name\s+is\s+(?P<value>[A-Z][A-Za-z .'-]{0,50}?)(?=[,.!?;]|$)",
            ),
            "User", "Person", "HAS_NAME",
        ),
        EvidenceRule(
            "explicit_user_age", ("personal",),
            (
                r"\bmy\s+age\s+is\s+(?P<value>\d{1,3})\b",
                r"\bi\s+am\s+(?P<value>\d{1,3})\s+years?\s+old\b",
                r"\bi['’]m\s+(?P<value>\d{1,3})\s+years?\s+old\b",
                r"\bthe\s+user\s+is\s+(?P<value>\d{1,3})\s+years?\s+old\b",
            ),
            "User", "Person", "HAS_AGE", 0, 130,
        ),
        EvidenceRule(
            "explicit_user_employment", ("personal",),
            (
                r"\b(?:i|the user)\s+(?:(?:am|is)\s+)?(?:currently\s+)?work(?:s|ing)?\s+at\s+(?P<value>[A-Z][\w&.' -]{1,60}?)(?=[,.!?;]|$)",
                r"\b(?:i|the user)\s+(?:am|is)\s+employed\s+by\s+(?P<value>[A-Z][\w&.' -]{1,60}?)(?=[,.!?;]|$)",
            ),
            "User", "Person", "WORKS_AT",
        ),
        EvidenceRule(
            "explicit_user_residence", ("personal",),
            (
                r"\b(?:i|the user)\s+(?:currently\s+)?live(?:s)?\s+in\s+(?P<value>[A-Z][\w .' -]{1,60}?)(?=[,.!?;]|$)",
                r"\b(?:i|the user)\s+(?:am|is)\s+based\s+in\s+(?P<value>[A-Z][\w .' -]{1,60}?)(?=[,.!?;]|$)",
            ),
            "User", "Person", "LIVES_IN",
        ),
        EvidenceRule(
            "explicit_user_tool_use", ("personal",),
            (
                r"\b(?:i|the user)\s+(?:currently\s+)?use\s+(?P<value>[A-Z][\w.+# -]{0,50}?)(?=\s+(?:for|as|at|there|but|however|although|whereas)\b|[,.!?;]|$)",
            ),
            "User", "Person", "USES",
        ),
        EvidenceRule(
            "explicit_user_nonuse", ("personal",),
            (
                r"\b(?:i|the user)\s+(?:do not|don't|does not|doesn't|never)\s+use\s+(?P<value>[A-Z][\w.+# -]{0,50}?)(?=\s+(?:for|as)\b|[,.!?;]|$)",
                r"\b(?:but|however|although|whereas)\s+(?:do not|don't|does not|doesn't|never)\s+use\s+(?P<value>[A-Z][\w.+# -]{0,50}?)(?=[,.!?;]|$)",
            ),
            "User", "Person", "DOES_NOT_USE",
        ),
        EvidenceRule(
            "explicit_user_nonemployment", ("personal",),
            (
                r"\b(?:i|the user)\s+(?:do not|don't|does not|doesn't|never)\s+work\s+at\s+(?P<value>[A-Z][\w&.' -]{1,60}?)(?=[,.!?;]|$)",
            ),
            "User", "Person", "DOES_NOT_WORK_AT",
        ),
        EvidenceRule(
            "explicit_user_nonresidence", ("personal",),
            (
                r"\b(?:i|the user)\s+(?:do not|don't|does not|doesn't|never)\s+live\s+in\s+(?P<value>[A-Z][\w .' -]{1,60}?)(?=[,.!?;]|$)",
            ),
            "User", "Person", "DOES_NOT_LIVE_IN",
        ),
        EvidenceRule(
            "explicit_user_preference", ("personal",),
            (
                r"\b(?:i|the user)\s+(?:like|likes|love|loves|enjoy|enjoys)\s+(?P<value>[A-Z][\w.+# -]{0,50}?)(?=\s+(?:but|however|although|whereas|when|while|if)\b|[,.!?;]|$)",
            ),
            "User", "Person", "LIKES",
        ),
        EvidenceRule(
            "explicit_user_preference", ("personal",),
            (
                r"\b(?:i|the user)\s+(?:prefer|prefers)\s+(?P<value>[A-Z][\w.+# -]{0,50}?)(?=\s+(?:but|however|although|whereas|when|while|if)\b|[,.!?;]|$)",
            ),
            "User", "Person", "PREFERS",
        ),
        EvidenceRule(
            "explicit_user_dislike", ("personal",),
            (
                r"\b(?:i|the user)\s+(?:do not|don't|does not|doesn't|never)\s+(?:like|likes|prefer|prefers)\s+(?P<value>[A-Z][\w.+# -]{0,50}?)(?=[,.!?;]|$)",
                r"\b(?:but|however|although|whereas)\s+(?:do not|don't|does not|doesn't|never)\s+(?:like|prefer)\s+(?P<value>[A-Z][\w.+# -]{0,50}?)(?=[,.!?;]|$)",
            ),
            "User", "Person", "DOES_NOT_LIKE",
        ),
    )

    _PREDICATE_CUES = {
        "HAS_NAME": (r"\bname\s+is\b", r"\bcalled\b"),
        "HAS_AGE": (r"\bage\s+is\b", r"\byears?\s+old\b"),
        "WORKS_AT": (r"\bwork(?:s|ed|ing)?\s+at\b", r"\bemployed\s+by\b"),
        "LIVES_IN": (r"\blive(?:s|d)?\s+in\b", r"\bbased\s+in\b"),
        "USES": (r"\buse(?:s|d|ing)?\b",),
        "USES_AT": (r"\buse(?:s|d|ing)?\b",),
        "USES_FOR": (r"\buse(?:s|d|ing)?\b[^.!?;]{0,100}\bfor\b",),
        "USES_AS": (r"\buse(?:s|d|ing)?\b[^.!?;]{0,100}\bas\b",),
        "DEPENDS_ON": (
            r"\bdepends?\s+on\b",
            r"\brequires?\b",
            r"\brelies?\s+on\b",
        ),
        "USED_FOR": (
            r"\buse(?:s|d|ing)?\b[^.!?;]{0,100}\bfor\b",
            r"\b(?:is\s+)?used\s+for\b",
        ),
        "SERVES_AS": (r"\bserves?\s+as\b",),
        "LIKES": (r"\b(?:like|likes|love|loves|enjoy|enjoys)\b",),
        "PREFERS": (r"\b(?:prefer|prefers)\b",),
        "PREFERRED_WHEN_USING": (
            r"\b(?:when|while)\s+(?:(?:i|the user)\s+)?(?:am\s+)?using\b",
        ),
        "IS_A": (r"\bis\s+(?:a|an)\b", r"\bare\s+(?:a|an)\b"),
        "IS_NOT_A": (r"\b(?:is not|isn't)\s+(?:a|an)\b",),
        "LOCATED_IN": (r"\b(?:located|based)\s+in\b", r"\bin\b", r"\bat\b"),
        "ATTENDED": (r"\b(?:attend|attended|joined|participated\s+in|went\s+to)\b",),
        "DID_NOT_ATTEND": (r"\b(?:did not|didn't|never)\s+(?:attend|join|participate|go)\b",),
        "DID_NOT_PARTICIPATE_IN": (r"\b(?:did not|didn't|never)\s+participate\s+in\b",),
        "PARTICIPATED_IN": (r"\b(?:participat(?:e|ed|ing)\s+in|presented|agreed|contributed|spoke)\b",),
        "FOLLOWS_PROCEDURE": (r"\b(?:follow|follows|followed|use|uses)\b",),
        "DOES_NOT_USE": (r"\b(?:do not|don't|does not|doesn't|never)\s+use\b",),
        "DOES_NOT_LIKE": (r"\b(?:do not|don't|does not|doesn't|never)\s+(?:like|prefer|enjoy)\b",),
        "DOES_NOT_WORK_AT": (r"\b(?:do not|don't|does not|doesn't|never)\s+work\s+at\b",),
        "DOES_NOT_LIVE_IN": (r"\b(?:do not|don't|does not|doesn't|never)\s+live\s+in\b",),
        "DID_NOT_ATTEND": (r"\b(?:did not|didn't|never)\s+(?:attend|join|participate|go)\b",),
    }

    _NEGATIVE_PREDICATES = {
        "USES": ("DOES_NOT_USE", r"\b(?:do not|don't|does not|doesn't|never)\s+use\b"),
        "IS_A": ("IS_NOT_A", r"\b(?:is not|isn't)\s+(?:a|an)\b"),
        "LIKES": ("DOES_NOT_LIKE", r"\b(?:do not|don't|does not|doesn't|never)\s+(?:like|prefer|enjoy)\b"),
        "WORKS_AT": ("DOES_NOT_WORK_AT", r"\b(?:do not|don't|does not|doesn't|never)\s+work\s+at\b"),
        "LIVES_IN": ("DOES_NOT_LIVE_IN", r"\b(?:do not|don't|does not|doesn't|never)\s+live\s+in\b"),
        "ATTENDED": ("DID_NOT_ATTEND", r"\b(?:did not|didn't|never)\s+(?:attend|join|participate|go)\b"),
        "PARTICIPATED_IN": ("DID_NOT_PARTICIPATE_IN", r"\b(?:did not|didn't|never)\s+participate\s+in\b"),
    }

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
            issues.append(self._issue("invalid_source", "source must be an object.", "source", "blocking"))
            source = {}

        evidence_text = evidence if isinstance(evidence, str) and evidence.strip() else source.get("evidence")
        evidence_text = evidence_text if isinstance(evidence_text, str) else ""
        content = document.get("content")
        content_text = content if isinstance(content, str) else ""
        support_text = evidence_text or content_text

        entities = document.setdefault("entities", [])
        relationships = document.setdefault("relationships", [])
        metadata = document.setdefault("metadata", {})
        if not isinstance(entities, list):
            issues.append(self._issue("invalid_entities", "entities must be a list.", "entities", "blocking"))
            entities = []
        if not isinstance(relationships, list):
            issues.append(self._issue("invalid_relationships", "relationships must be a list.", "relationships", "blocking"))
            relationships = []
        if not isinstance(metadata, dict):
            issues.append(self._issue("invalid_metadata", "metadata must be an object.", "metadata", "blocking"))
            metadata = {}
            document["metadata"] = metadata

        self._inspect_entities(entities, issues, repairs)
        self._inspect_relationships(relationships, issues, repairs)
        self._apply_evidence_rules(document, entities, relationships, speaker, support_text, repairs)
        # Recover omitted graph endpoints from the original source before edge
        # discovery. This is deliberately open-vocabulary: the model proposes
        # entity labels, while this engine enforces source grounding.
        if self._entity_discoverer is not None and support_text:
            try:
                proposed_entities = self._entity_discoverer(
                    support_text,
                    speaker,
                    str(document.get("memory_type", "")),
                    entities,
                )
                if not isinstance(proposed_entities, list):
                    raise ValueError("Entity discoverer must return a list.")
                known = {
                    self._norm(item.get("name"))
                    for item in entities if isinstance(item, dict)
                    and isinstance(item.get("name"), str)
                }
                for item in proposed_entities:
                    if not isinstance(item, dict):
                        raise ValueError("Entity discovery returned a non-object entity.")
                    name = item.get("name")
                    entity_type = item.get("type")
                    if (
                        not isinstance(name, str) or not name.strip()
                        or not isinstance(entity_type, str) or not entity_type.strip()
                    ):
                        raise ValueError("Discovered entities require non-empty name and type.")
                    name = name.strip()
                    if not self._mentioned(name, support_text):
                        raise ValueError(
                            f"Discovered entity {name!r} is not explicitly present in source evidence."
                        )
                    key = self._norm(name)
                    if key in known:
                        continue
                    entities.append({"name": name, "type": entity_type.strip()})
                    known.add(key)
                    repairs.append(self._repair(
                        "discover_source_supported_entity",
                        "entities",
                        None,
                        {"name": name, "type": entity_type.strip()},
                        "Recovered a source-mentioned entity omitted by the initial extraction.",
                        support_text,
                    ))
            except Exception as exc:
                issues.append(self._issue(
                    "entity_discovery_unavailable",
                    f"Entity discovery failed; graph completeness cannot be established: {type(exc).__name__}: {exc}",
                    "entities",
                    "blocking",
                ))
        # Resolve source-supported endpoints on extractor-provided edges before
        # dynamic discovery. Discovery is deliberately restricted to known
        # entities, so an omitted entity endpoint must be repaired first.
        self._repair_or_flag_relationship_endpoints(
            entities, relationships, support_text, speaker, repairs, issues
        )
        if self._relationship_discoverer is not None and support_text and len(entities) >= 2:
            try:
                proposed = self._relationship_discoverer(
                    support_text,
                    speaker,
                    str(document.get("memory_type", "")),
                    entities,
                    relationships,
                )
                if not isinstance(proposed, list):
                    raise ValueError("Relationship discoverer must return a list.")
                for relation in proposed:
                    if not isinstance(relation, dict) or set(relation) != {"subject", "predicate", "object"}:
                        raise ValueError("Relationship discoverer returned an invalid edge.")
                    if not self._find_entity(entities, relation.get("subject")) or not self._find_entity(entities, relation.get("object")):
                        raise ValueError("Discovered relationship endpoint is not an extracted entity.")
                    relationships.append(deepcopy(relation))
                    repairs.append(self._repair(
                        "discover_source_supported_relationship",
                        "relationships",
                        None,
                        relation,
                        "Proposed by dynamic source-level relationship discovery; it must pass relationship verification before saving.",
                        support_text,
                    ))
            except Exception as exc:
                issues.append(self._issue(
                    "relationship_discovery_unavailable",
                    f"Dynamic relationship discovery failed; graph completeness cannot be established: {type(exc).__name__}: {exc}",
                    "relationships",
                    "blocking",
                ))
        self._repair_or_flag_relationship_endpoints(
            entities, relationships, support_text, speaker, repairs, issues
        )
        # Freeze relationship ordering before generating JEV issue paths. The
        # correction loop relies on relationships[n] referring to this exact
        # list, including dynamically discovered edges.
        self._deduplicate_relationships(relationships, repairs)
        self._check_relationship_evidence(
            relationships, support_text, speaker, metadata, repairs, issues,
            memory_type=str(document.get("memory_type", "")),
        )
        self._check_dependency_metadata(
            metadata, entities, support_text, speaker, repairs, issues,
            memory_type=str(document.get("memory_type", "")),
        )
        self._check_orphan_entities(
            document, entities, relationships, support_text, repairs, issues
        )
        self._validate_typed_memory(
            document, entities, support_text, speaker, repairs, issues
        )
        self._deduplicate_entities(entities, repairs)
        self._deduplicate_relationships(relationships, repairs)

        status = (
            "invalid" if any(item["severity"] == "blocking" for item in issues)
            else "repaired" if repairs
            else "valid_with_warnings" if issues
            else "clean"
        )
        metadata["integrity_report"] = {
            "engine_version": self.VERSION,
            "status": status,
            "issues": deepcopy(issues),
            "repairs": deepcopy(repairs),
            "evidence_checked": bool(support_text),
        }
        return IntegrityResult(document, issues, repairs)

    def _apply_evidence_rules(
        self,
        document: dict[str, Any],
        entities: list[Any],
        relationships: list[Any],
        speaker: str,
        evidence: str,
        repairs: list[dict[str, Any]],
    ) -> None:
        # Production uses source-level LLM relationship discovery followed by
        # JEV evidence verification. Do not run the legacy predicate-specific
        # regex repair catalogue in that mode: it is only an offline fallback
        # for deployments that have no dynamic discoverer configured.
        if self._relationship_discoverer is not None:
            return

        memory_type = document.get("memory_type")
        # Parse the claim from the original user evidence, then scope it to
        # this extracted memory by requiring the captured entity/value to occur
        # in this memory's own content. Do not require identical wording:
        # "My age is 19" and "The user is 19 years old" are equivalent
        # representations. This value-level gate prevents sibling facts from
        # inheriting one another's repairs.
        memory_content = document.get("content")
        memory_content = memory_content if isinstance(memory_content, str) else ""
        if not evidence or not memory_content:
            return
        rule_evidence = evidence
        for rule in self._USER_RULES:
            if memory_type not in rule.memory_types or speaker != "user":
                continue
            match = next(
                (
                    found
                    for pattern in rule.patterns
                    if (found := re.search(pattern, evidence, flags=re.IGNORECASE))
                    and self._mentioned(found.group("value"), memory_content)
                ),
                None,
            )
            if match is None:
                continue
            value = match.group("value").strip().strip(" .,!?:;")
            if not value:
                continue
            if rule.min_value is not None or rule.max_value is not None:
                try:
                    number = int(value)
                except ValueError:
                    continue
                if (rule.min_value is not None and number < rule.min_value) or (
                    rule.max_value is not None and number > rule.max_value
                ):
                    continue
                value = str(number)

            # EvidenceRule predicates are canonical graph labels. Preserve their
            # established spelling here (e.g. DOES_NOT_USE); deduplication
            # normalizes legacy labels separately.
            predicate = str(rule.predicate).upper()

            # A positive lexical rule can also match the verb inside a
            # negative clause ("do not use Docker"). Before adding a positive
            # edge, check whether this exact object is governed by the
            # corresponding negative construction in its own clause.
            negative_for_positive = self._NEGATIVE_PREDICATES.get(predicate)
            if (
                negative_for_positive is not None
                and self._cue_applies_to_object(
                    evidence,
                    value,
                    (negative_for_positive[1],),
                    expected_negative=True,
                )
            ):
                continue

            expected = {"subject": rule.subject, "predicate": predicate, "object": value}
            self._ensure_entity(entities, rule.subject, rule.subject_type, repairs, rule_evidence)
            self._ensure_entity(
                entities, value, self._infer_entity_type(value, predicate),
                repairs, rule_evidence,
            )
            related_predicates = {predicate, normalize_relationship_predicate(predicate)}
            for positive_predicate, (negative_predicate, _pattern) in self._NEGATIVE_PREDICATES.items():
                if predicate == positive_predicate:
                    related_predicates.update({negative_predicate, normalize_relationship_predicate(negative_predicate)})
                elif predicate in {negative_predicate, normalize_relationship_predicate(negative_predicate)}:
                    related_predicates.update({positive_predicate, normalize_relationship_predicate(positive_predicate)})
            single_valued = predicate in {"HAS_AGE", "HAS_NAME", "LIVES_IN"}
            matches = [
                index for index, relation in enumerate(relationships)
                if isinstance(relation, dict)
                and self._norm(relation.get("subject")) == self._norm(rule.subject)
                and normalize_relationship_predicate(str(relation.get("predicate", ""))) in related_predicates
                and (
                    self._norm(relation.get("object")) == self._norm(value)
                    or (
                        single_valued
                        and normalize_relationship_predicate(str(relation.get("predicate", ""))) == predicate
                    )
                )
            ]
            if matches:
                index = matches[0]
                before = deepcopy(relationships[index])
                relationships[index] = expected
                if before != expected:
                    repairs.append(self._repair(
                        rule.name, f"relationships[{index}]", before, expected,
                        "Reconciled the extracted relation to the explicit source statement.",
                        rule_evidence,
                    ))
                for duplicate_index in reversed(matches[1:]):
                    removed = relationships.pop(duplicate_index)
                    repairs.append(self._repair(
                        "remove_duplicate_evidence_relationship",
                        f"relationships[{duplicate_index}]", removed, None,
                        "Removed a repeated relation for the same explicitly stated fact.",
                        rule_evidence,
                    ))
            else:
                relationships.append(expected)
                repairs.append(self._repair(
                    rule.name, "relationships", None, expected,
                    "Added a relation directly supported by the original input.",
                    rule_evidence,
                ))

            # Generic semantic copula: "X is a Y". Both endpoint strings must be
        # present in the source; no relation is inferred from entity co-occurrence.
        if memory_type == "semantic":
            match = re.search(
                r"\b(?P<subject>[A-Z][A-Za-z0-9_.+#-]*(?:\s+[A-Z][A-Za-z0-9_.+#-]*)*)\s+is\s+(?:a|an)\s+(?P<object>[A-Za-z][A-Za-z0-9 _.-]{1,50}?)(?=[,.!?;]|$)",
                evidence,
                re.IGNORECASE,
            )
            if match:
                subject = match.group("subject").strip()
                obj = match.group("object").strip()
                if subject and obj:
                    self._ensure_entity(entities, subject, "Concept", repairs, rule_evidence)
                    self._ensure_entity(entities, obj, "Concept", repairs, rule_evidence)
                    subject_entity = self._find_entity(entities, subject)
                    object_entity = self._find_entity(entities, obj)
                    expected = {
                        "subject": subject_entity["name"] if subject_entity else subject,
                        "predicate": "IS_A",
                        "object": object_entity["name"] if object_entity else obj,
                    }
                    if not any(
                        isinstance(rel, dict)
                        and self._norm(rel.get("subject")) == self._norm(subject)
                        and normalize_relationship_predicate(str(rel.get("predicate", ""))) == "IS_A"
                        and self._norm(rel.get("object")) == self._norm(obj)
                        for rel in relationships
                    ):
                        relationships.append(expected)
                        repairs.append(self._repair(
                            "explicit_semantic_is_a", "relationships", None, expected,
                            "Added an IS_A relation explicitly expressed in the source.",
                            rule_evidence,
                        ))

        # Explicit negative semantic copulas must not be stored as positive IS_A edges.
        if memory_type == "semantic":
            negative_match = re.search(
                r"\b(?P<subject>[A-Z][A-Za-z0-9_.+#-]*(?:\s+[A-Z][A-Za-z0-9_.+#-]*)*)\s+(?:is not|isn't)\s+(?:a|an)\s+(?P<object>[A-Za-z][A-Za-z0-9 _.-]{1,50}?)(?=[,.!?;]|$)",
                evidence,
                re.IGNORECASE,
            )
            if negative_match:
                subject = negative_match.group("subject").strip()
                obj = negative_match.group("object").strip()
                self._ensure_entity(entities, subject, "Concept", repairs, rule_evidence)
                self._ensure_entity(entities, obj, "Concept", repairs, rule_evidence)
                subject_entity = self._find_entity(entities, subject)
                object_entity = self._find_entity(entities, obj)
                expected = {
                    "subject": subject_entity["name"] if subject_entity else subject,
                    "predicate": "IS_NOT_A",
                    "object": object_entity["name"] if object_entity else obj,
                }
                if not any(
                    isinstance(rel, dict)
                    and self._norm(rel.get("subject")) == self._norm(expected["subject"])
                    and normalize_relationship_predicate(str(rel.get("predicate", ""))) == "IS_NOT_A"
                    and self._norm(rel.get("object")) == self._norm(expected["object"])
                    for rel in relationships
                ):
                    relationships.append(expected)
                    document.setdefault("metadata", {})["polarity"] = "negative"
                    repairs.append(self._repair(
                        "explicit_negative_semantic_relation", "relationships", None, expected,
                        "Added a negative IS_A relation explicitly expressed in the source.",
                        rule_evidence,
                    ))

        # Episodic relationships are reconstructed only from explicit event
        # wording and typed participant/location fields supported by the source.
        if memory_type == "episodic":
            details = document.get("episodic_details")
            details = details if isinstance(details, dict) else {}
            event_match = re.search(
                r"\b((?:[A-Za-z][\w'-]*\s+){0,3}(?:project\s+review|design\s+review|code\s+review|meeting|review|appointment|interview|conference|workshop|presentation|deployment|release|launch|incident|call|session))\b",
                evidence,
                re.IGNORECASE,
            )
            if event_match:
                event_name = event_match.group(1).strip()
                words = event_name.split()
                leading_noise = {
                    "the", "a", "an", "that", "this", "at", "in", "during",
                    "after", "before", "user", "attended", "attend", "joined",
                    "join", "went", "participated", "participate", "held", "had",
                    "did", "do", "does", "not", "never", "was", "cancelled",
                    "canceled", "didn", "doesn",
                }
                while words and words[0].casefold() in leading_noise:
                    words.pop(0)
                event_name = " ".join(words)
                participants = details.get("participants") or []
                user_participates = any(
                    self._norm(person) in {"user", "i", "me", "the user"}
                    for person in participants
                )
                if speaker == "user" and user_participates:
                    predicate = (
                        "ATTENDED"
                        if re.search(r"\b(attend(?:ed)?|went to|joined)\b", rule_evidence, re.IGNORECASE)
                        else "PARTICIPATED_IN"
                    )
                    self._ensure_entity(entities, "User", "Person", repairs, rule_evidence)
                    self._ensure_entity(entities, event_name, "Event", repairs, rule_evidence)
                    expected = {"subject": "User", "predicate": predicate, "object": event_name}
                    if not any(
                        isinstance(rel, dict)
                        and self._norm(rel.get("subject")) == "user"
                        and normalize_relationship_predicate(str(rel.get("predicate", ""))) == predicate
                        and self._norm(rel.get("object")) == self._norm(event_name)
                        for rel in relationships
                    ):
                        relationships.append(expected)
                        repairs.append(self._repair(
                            "explicit_event_participation", "relationships", None, expected,
                            "The source explicitly describes the user participating in this event.",
                            rule_evidence,
                        ))

                location = details.get("location")
                if isinstance(location, str) and location.strip() and self._mentioned(location, rule_evidence):
                    self._ensure_entity(entities, event_name, "Event", repairs, rule_evidence)
                    self._ensure_entity(entities, location, "Location", repairs, rule_evidence)
                    expected = {"subject": event_name, "predicate": "LOCATED_IN", "object": location}
                    if not any(
                        isinstance(rel, dict)
                        and self._norm(rel.get("subject")) == self._norm(event_name)
                        and normalize_relationship_predicate(str(rel.get("predicate", ""))) == "LOCATED_IN"
                        and self._norm(rel.get("object")) == self._norm(location)
                        for rel in relationships
                    ):
                        relationships.append(expected)
                        repairs.append(self._repair(
                            "explicit_event_location", "relationships", None, expected,
                            "The event and its location are both explicitly grounded in the source.",
                            rule_evidence,
                        ))

    def _repair_or_flag_relationship_endpoints(
        self,
        entities: list[Any],
        relationships: list[Any],
        evidence: str,
        speaker: str,
        repairs: list[dict[str, Any]],
        issues: list[dict[str, Any]],
    ) -> None:
        for index, relation in enumerate(relationships):
            if not isinstance(relation, dict):
                continue
            for endpoint in ("subject", "object"):
                name = relation.get(endpoint)
                if not isinstance(name, str) or not name.strip():
                    continue
                if endpoint == "subject":
                    normalized_subject = self._norm(name)
                    canonical_subject = None
                    if speaker == "user" and normalized_subject in {
                        "i", "me", "my", "myself", "the user", "user",
                    }:
                        canonical_subject = "User"
                    elif speaker == "assistant" and normalized_subject in {
                        "i", "me", "my", "myself", "the assistant", "assistant",
                    }:
                        canonical_subject = "Assistant"
                    if canonical_subject and canonical_subject != name:
                        before = name
                        name = canonical_subject
                        relation[endpoint] = canonical_subject
                        repairs.append(self._repair(
                            "normalize_speaker_entity",
                            f"relationships[{index}].{endpoint}",
                            before,
                            canonical_subject,
                            "Resolved a first-person relationship subject to the authenticated speaker.",
                            evidence,
                        ))
                matching_entity = self._find_entity(entities, name)
                if matching_entity:
                    # Entity membership alone is not evidence that the source
                    # mentioned this endpoint. The extractor can hallucinate an
                    # entity and then make its relationships structurally valid.
                    # Enforce source grounding independently of JEV so a
                    # supported verdict cannot legitimize an invented endpoint.
                    if not self._mentioned(name, evidence):
                        issue_path = f"relationships[{index}].{endpoint}"
                        if not any(
                            issue.get("code") == "relationship_endpoint_not_in_source"
                            and issue.get("path") == issue_path
                            for issue in issues
                        ):
                            issues.append(self._issue(
                                "relationship_endpoint_not_in_source",
                                f"Relationship {endpoint} {name!r} exists in entities but is not mentioned in the original source evidence.",
                                issue_path,
                                "blocking",
                            ))
                        continue
                    canonical_name = matching_entity.get("name")
                    if isinstance(canonical_name, str) and canonical_name != name:
                        before = name
                        relation[endpoint] = canonical_name
                        repairs.append(self._repair(
                            "canonicalize_relationship_endpoint",
                            f"relationships[{index}].{endpoint}",
                            before,
                            canonical_name,
                            "Aligned relationship endpoint spelling with its entity record.",
                            evidence,
                        ))
                    continue
                if self._mentioned(name, evidence):
                    entity_type = "Person" if self._norm(name) in {"user", "assistant"} else self._infer_entity_type(
                        name, str(relation.get("predicate", ""))
                    )
                    self._ensure_entity(entities, name, entity_type, repairs, evidence)
                else:
                    issues.append(self._issue(
                        "relationship_endpoint_missing_entity",
                        f"Relationship {endpoint} {name!r} is not represented by a source-supported entity.",
                        f"relationships[{index}].{endpoint}",
                        "blocking",
                    ))

    @classmethod
    def _cue_applies_to_object(
        cls,
        evidence: str,
        object_name: str,
        patterns: tuple[str, ...],
        *,
        expected_negative: bool | None = None,
    ) -> bool:
        """Check predicate wording and object in the same local clause."""
        separators = r"[.!?;]|\b(?:but|however|although|whereas|while)\b"
        for pattern in patterns:
            for match in re.finditer(pattern, evidence, re.IGNORECASE):
                left = re.split(
                    separators, evidence[:match.start()], flags=re.IGNORECASE
                )[-1]
                right = re.split(
                    separators, evidence[match.end():], maxsplit=1,
                    flags=re.IGNORECASE,
                )[0]
                if not (
                    cls._mentioned(object_name, left)
                    or cls._mentioned(object_name, right)
                ):
                    continue
                left_tail = left[-35:]
                # Preserve the boundary whitespace between negator and cue:
                # in "do not use", the matched cue starts after "do not ".
                negated = bool(re.search(
                    r"\b(?:do not|don't|does not|doesn't|did not|didn't|never|not|isn't|wasn't|won't|can't)(?:\s+(?:[a-z][a-z'-]*)){0,2}\s*$",
                    left_tail,
                    re.IGNORECASE,
                )) or cls._contains_negation(match.group(0))
                if expected_negative is None or negated == expected_negative:
                    return True
        return False

    def _check_relationship_evidence(
        self,
        relationships: list[Any],
        evidence: str,
        speaker: str,
        metadata: dict[str, Any],
        repairs: list[dict[str, Any]],
        issues: list[dict[str, Any]],
        *,
        memory_type: str = "",
    ) -> None:
        original_polarity = metadata.get("polarity")

        # Subject/actor attribution is evaluated by the semantic verifier below.
        # A local predicate/cue vocabulary cannot safely handle ellipsis,
        # imperatives, passive voice, pro-drop languages, or paraphrases across
        # all memory types. Keep source text and speaker in verifier input
        # rather than rejecting claims through a narrow lexical heuristic.
        if self._relationship_verifier is not None and evidence and relationships:
            try:
                verifier_input = [item for item in relationships if isinstance(item, dict)]
                verdicts = self._relationship_verifier(
                    evidence, speaker, memory_type, verifier_input
                )
            except Exception as exc:
                verdicts = []
                verification_error = f"{type(exc).__name__}: {exc}"
            else:
                verification_error = None

            relation_indexes = [
                index for index, item in enumerate(relationships)
                if isinstance(item, dict)
            ]
            # Treat malformed JEV output as verifier failure, never as evidence
            # that the extractor made a bad claim.
            if verification_error is None:
                expected_count = len(relation_indexes)
                if not isinstance(verdicts, list) or len(verdicts) != expected_count:
                    verification_error = "Verifier returned an incomplete result set."
                else:
                    for expected_index, item in enumerate(verdicts):
                        if (
                            not isinstance(item, dict)
                            or item.get("index") != expected_index
                            or item.get("verdict") not in {
                                "supported", "contradicted", "insufficient"
                            }
                            or not isinstance(item.get("reason", ""), str)
                            or not (
                                isinstance(item.get("evidence"), str)
                                or isinstance(item.get("evidence_quote", ""), str)
                            )
                        ):
                            verification_error = (
                                f"Verifier returned a malformed result for relationship "
                                f"{expected_index}."
                            )
                            break
            if verification_error is not None or len(verdicts) != len(relation_indexes):
                for index in relation_indexes:
                    issues.append(self._issue(
                        "relationship_verification_unavailable",
                        "Semantic evidence verification did not return a complete result; "
                        "the claim was not accepted. "
                        + (verification_error or "Incomplete verifier response."),
                        f"relationships[{index}]",
                        "blocking",
                    ))
            else:
                for index, verdict in zip(relation_indexes, verdicts):
                    status = verdict.get("verdict") if isinstance(verdict, dict) else None
                    quote = verdict.get("evidence_quote", "") if isinstance(verdict, dict) else ""
                    reason = verdict.get("reason", "") if isinstance(verdict, dict) else ""
                    source_is_bound = (
                        isinstance(verdict, dict)
                        and verdict.get("evidence") == evidence
                        and bool(evidence.strip())
                    )
                    quote_is_grounded = (
                        isinstance(quote, str) and bool(quote.strip())
                        and quote.casefold() in evidence.casefold()
                    )
                    if status != "supported" or not (
                        source_is_bound or quote_is_grounded
                    ):
                        detail = (
                            f"Relationship verifier classified this claim as {status!r}. {reason}".strip()
                            if status in {"contradicted", "insufficient"}
                            else "Semantic verifier did not provide a valid verbatim source quotation."
                        )
                        issues.append(self._issue(
                            "relationship_not_supported_by_evidence",
                            detail,
                            f"relationships[{index}]",
                            "blocking",
                        ))
        else:
            for index, relation in enumerate(relationships):
                if not isinstance(relation, dict):
                    continue
                subject = str(relation.get("subject", ""))
                obj = str(relation.get("object", ""))
                predicate = normalize_relationship_predicate(
                    str(relation.get("predicate", ""))
                )
                if not evidence:
                    issues.append(self._issue(
                        "relationship_without_source_evidence",
                        "Relationship cannot be checked because source evidence is missing.",
                        f"relationships[{index}]",
                        "warning",
                    ))
                    continue

                negative_rewrite = self._NEGATIVE_PREDICATES.get(predicate)
                if negative_rewrite and self._cue_applies_to_object(
                    evidence, obj, (negative_rewrite[1],), expected_negative=True
                ):
                    before = relation.get("predicate")
                    relation["predicate"] = negative_rewrite[0]
                    repairs.append(self._repair(
                        "preserve_explicit_negation",
                        f"relationships[{index}].predicate",
                        before,
                        negative_rewrite[0],
                        "The source explicitly negates this relationship for this object; the graph predicate preserves that polarity.",
                        evidence,
                    ))
                    predicate = negative_rewrite[0]

                expected_negative = predicate.startswith(
                    ("DOES_NOT_", "DID_NOT_", "IS_NOT_", "NOT_")
                )
                subject_supported = (
                    self._mentioned(subject, evidence)
                    or (
                        speaker == "user"
                        and self._norm(subject) in {"user", "the user", "i", "me"}
                    )
                    or (
                        speaker == "assistant"
                        and self._norm(subject) in {"assistant", "i", "me", "myself"}
                    )
                )
                object_supported = self._mentioned(obj, evidence)
                cues = self._PREDICATE_CUES.get(predicate)
                if cues is None:
                    predicate_terms = [
                        term for term in predicate.casefold().split("_")
                        if term not in {
                            "has", "does", "did", "not", "is", "in", "at",
                            "to", "with", "of",
                        }
                    ]
                    cues = tuple(
                        r"\b" + re.escape(term.rstrip("s"))
                        + r"(?:s|ed|ing)?\b"
                        for term in predicate_terms
                    )
                cue_supported = bool(cues) and self._cue_applies_to_object(
                    evidence,
                    obj,
                    cues,
                    expected_negative=expected_negative,
                )
                if not (subject_supported and object_supported and cue_supported):
                    issues.append(self._issue(
                        "relationship_not_supported_by_evidence",
                        "The source does not clearly support this subject-predicate-object relationship in the same statement.",
                        f"relationships[{index}]",
                        "blocking",
                    ))

        polarities = [
            str(relation.get("predicate", "")).upper().startswith(
                ("DOES_NOT_", "DID_NOT_", "IS_NOT_", "NOT_")
            )
            for relation in relationships if isinstance(relation, dict)
        ]
        if polarities:
            has_positive = any(not value for value in polarities)
            has_negative = any(polarities)
            if has_positive and has_negative:
                if "polarity" in metadata:
                    before = metadata.pop("polarity")
                    repairs.append(self._repair(
                        "remove_global_mixed_polarity",
                        "metadata.polarity",
                        before,
                        None,
                        "The memory contains both positive and negative relations; polarity is retained on each predicate instead of one global field.",
                        evidence,
                    ))
            elif has_negative:
                if original_polarity != "negative":
                    metadata["polarity"] = "negative"
                    repairs.append(self._repair(
                        "align_global_negative_polarity",
                        "metadata.polarity",
                        original_polarity,
                        "negative",
                        "All relationships in this memory are explicitly negative in the source.",
                        evidence,
                    ))
            elif original_polarity == "negative":
                metadata["polarity"] = "positive"
                repairs.append(self._repair(
                    "align_global_positive_polarity",
                    "metadata.polarity",
                    "negative",
                    "positive",
                    "All relationships in this memory are supported as positive.",
                    evidence,
                ))

    def _check_orphan_entities(self, document, entities, relationships, evidence, repairs, issues):
        used = set()
        for relation in relationships:
            if isinstance(relation, dict):
                used.update(self._norm(relation.get(field)) for field in ("subject", "object"))
        details = " ".join(
            str(document.get(field) or "")
            for field in ("episodic_details", "semantic_details", "procedural_details")
        )
        searchable = f"{evidence} {document.get('content', '')} {details}"
        for index in range(len(entities) - 1, -1, -1):
            entity = entities[index]
            if not isinstance(entity, dict) or not isinstance(entity.get("name"), str):
                continue
            name = entity["name"]
            if self._norm(name) in used or self._mentioned(name, searchable):
                continue
            removed = entities.pop(index)
            repairs.append(self._repair(
                "remove_unsupported_orphan_entity",
                f"entities[{index}]",
                removed,
                None,
                "Removed an entity that was neither referenced nor supported by the source.",
                evidence,
            ))
            issues.append(self._issue(
                "orphan_entity",
                f"Entity {name!r} is neither referenced nor supported by source text or typed details.",
                f"entities[{index}]",
                "warning",
            ))


    def _validate_typed_memory(
        self,
        document: dict[str, Any],
        entities: list[Any],
        evidence: str,
        speaker: str,
        repairs: list[dict[str, Any]],
        issues: list[dict[str, Any]],
    ) -> None:
        memory_type = document.get("memory_type")
        if memory_type == "personal":
            first_person = bool(re.search(
                r"\b(?:i|me|my|myself|the user|user)\b",
                evidence,
                re.IGNORECASE,
            ))
            if first_person and not document.get("relationships"):
                issues.append(self._issue(
                    "personal_relationship_missing",
                    "A first-person personal fact has no structured relationship.",
                    "relationships",
                    "blocking" if self._relationship_discoverer is not None else "warning",
                ))
            polarity = (document.get("metadata") or {}).get("polarity")
            if polarity is not None and polarity not in {"positive", "negative", "uncertain"}:
                issues.append(self._issue(
                    "personal_polarity_invalid",
                    "Personal memory polarity must be positive, negative, or uncertain.",
                    "metadata.polarity",
                    "blocking",
                ))

        elif memory_type == "semantic":
            details = document.get("semantic_details")
            if not isinstance(details, dict):
                issues.append(self._issue(
                    "semantic_details_missing",
                    "Semantic memories require semantic_details.",
                    "semantic_details",
                    "blocking",
                ))
            else:
                support = details.get("supporting_evidence")
                if support is None:
                    support = []
                    details["supporting_evidence"] = support
                if not isinstance(support, list):
                    issues.append(self._issue(
                        "semantic_supporting_evidence_invalid",
                        "semantic_details.supporting_evidence must be a list.",
                        "semantic_details.supporting_evidence",
                        "blocking",
                    ))
                elif not support and evidence and details.get("assertion_status", "explicit") == "explicit":
                    details["supporting_evidence"] = [evidence]
                    repairs.append(self._repair(
                        "attach_semantic_source_evidence",
                        "semantic_details.supporting_evidence",
                        support, [evidence],
                        "Attached the exact source statement to an explicit semantic assertion.",
                        evidence,
                    ))
            if not document.get("relationships"):
                issues.append(self._issue(
                    "semantic_relationship_missing",
                    "Semantic memories require at least one supported relationship.",
                    "relationships",
                    "blocking",
                ))

        elif memory_type == "episodic":
            details = document.get("episodic_details")
            if not isinstance(details, dict):
                issues.append(self._issue(
                    "episodic_details_missing",
                    "Episodic memories require episodic_details.",
                    "episodic_details",
                    "blocking",
                ))
                return
            has_event_detail = any((
                details.get("event_id"), details.get("participants"),
                details.get("location"), details.get("actions"),
                details.get("outcome"), details.get("context"),
                (document.get("timespan") or {}).get("start")
                if isinstance(document.get("timespan"), dict) else None,
                (document.get("timespan") or {}).get("end")
                if isinstance(document.get("timespan"), dict) else None,
            ))
            if not has_event_detail:
                issues.append(self._issue(
                    "episodic_event_detail_missing",
                    "Episodic memories require at least one concrete event detail.",
                    "episodic_details",
                    "blocking",
                ))
            for field_name in ("participants",):
                values = details.get(field_name) or []
                if not isinstance(values, list):
                    issues.append(self._issue(
                        "episodic_participants_invalid",
                        "Episodic participants must be a list.",
                        f"episodic_details.{field_name}",
                        "blocking",
                    ))
                    continue
                for value in values:
                    self._ensure_typed_entity(value, entities, evidence, repairs, issues,
                                              f"episodic_details.{field_name}")
            location = details.get("location")
            if location:
                self._ensure_typed_entity(location, entities, evidence, repairs, issues,
                                          "episodic_details.location")
            actions = details.get("actions") or []
            if not isinstance(actions, list):
                issues.append(self._issue(
                    "episodic_actions_invalid",
                    "Episodic actions must be a list.",
                    "episodic_details.actions",
                    "blocking",
                ))
            else:
                orders = [item.get("order") for item in actions if isinstance(item, dict)]
                if len(orders) != len(actions) or orders != sorted(set(orders)):
                    issues.append(self._issue(
                        "episodic_action_order_invalid",
                        "Episodic actions must have unique, ascending order values.",
                        "episodic_details.actions",
                        "blocking",
                    ))

        elif memory_type == "procedural":
            details = document.get("procedural_details")
            if not isinstance(details, dict):
                issues.append(self._issue(
                    "procedural_details_missing",
                    "Procedural memories require procedural_details.",
                    "procedural_details",
                    "blocking",
                ))
                return
            steps = details.get("steps")
            if not isinstance(steps, list) or not steps:
                issues.append(self._issue(
                    "procedural_steps_missing",
                    "Procedural memories require at least one ordered step.",
                    "procedural_details.steps",
                    "blocking",
                ))
            else:
                orders = [step.get("order") for step in steps if isinstance(step, dict)]
                if len(orders) != len(steps) or orders != sorted(set(orders)):
                    issues.append(self._issue(
                        "procedural_step_order_invalid",
                        "Procedure steps must have unique, ascending order values.",
                        "procedural_details.steps",
                        "blocking",
                    ))
                for index, step in enumerate(steps):
                    if not isinstance(step, dict) or not isinstance(step.get("action"), str) or not step["action"].strip():
                        issues.append(self._issue(
                            "procedural_step_action_missing",
                            "Every procedure step requires a non-empty action.",
                            f"procedural_details.steps[{index}].action",
                            "blocking",
                        ))

        elif memory_type == "temporal":
            timespan = document.get("timespan")
            has_period = isinstance(timespan, dict) and bool(timespan.get("start") or timespan.get("end"))
            recurring = bool(re.search(r"\b(daily|weekly|monthly|yearly|every\s+(?:day|week|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", evidence, re.IGNORECASE))
            if not has_period and not recurring:
                issues.append(self._issue(
                    "temporal_anchor_missing",
                    "Temporal memories should include an explicit time span or recurring schedule.",
                    "timespan",
                    "warning",
                ))

        elif memory_type == "task":
            # Tasks may be ongoing without a due date. Still require language
            # that describes an actionable goal, plan, or piece of work.
            content = str(document.get("content") or "")
            if not content.strip():
                issues.append(self._issue(
                    "task_content_missing",
                    "Task memories require non-empty content.",
                    "content",
                    "blocking",
                ))
            # Task verbs are open-vocabulary. A fixed action-word list rejects
            # valid goals whenever users describe work with a new verb or domain
            # term. Extraction already classifies the statement; structural
            # validation here checks only that task content is present.
            status = (document.get("metadata") or {}).get("task_status")
            if status is not None and status not in {
                "planned", "in_progress", "blocked", "completed",
                "cancelled", "on_hold",
            }:
                issues.append(self._issue(
                    "task_status_invalid",
                    "metadata.task_status is not a supported task state.",
                    "metadata.task_status",
                    "blocking",
                ))

    def _ensure_typed_entity(
        self,
        name: Any,
        entities: list[Any],
        evidence: str,
        repairs: list[dict[str, Any]],
        issues: list[dict[str, Any]],
        path: str,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            issues.append(self._issue(
                "typed_entity_name_invalid", "Typed entity reference must be a non-empty string.",
                path, "blocking",
            ))
            return
        if self._find_entity(entities, name):
            return
        if self._mentioned(name, evidence):
            self._ensure_entity(entities, name, self._infer_entity_type(name, ""), repairs, evidence)
        else:
            issues.append(self._issue(
                "typed_entity_missing", f"Typed detail references {name!r}, which is not source-supported as an entity.",
                path, "blocking",
            ))

    def _check_dependency_metadata(
        self, metadata, entities, evidence, speaker, repairs, issues,
        *, memory_type="",
    ):
        """Validate metadata.depends_on as dependent -> dependency edges."""
        dependencies = metadata.get("depends_on", {})
        if dependencies is None:
            dependencies = {}
            metadata["depends_on"] = dependencies
            repairs.append(self._repair(
                "default_dependency_map", "metadata.depends_on", None, {},
                "Initialized the optional dependency map.", evidence,
            ))
        if not isinstance(dependencies, dict):
            issues.append(self._issue(
                "dependency_map_invalid",
                "metadata.depends_on must map dependent entity names to dependency entity names.",
                "metadata.depends_on", "blocking",
            ))
            return
        edges = []
        paths = []
        for dependent, dependency in dependencies.items():
            path = f"metadata.depends_on[{dependent!r}]"
            if not isinstance(dependent, str) or not dependent.strip() or not isinstance(dependency, str) or not dependency.strip():
                issues.append(self._issue(
                    "dependency_endpoint_invalid",
                    "Each dependency entry must contain two non-empty entity names.",
                    path, "blocking",
                ))
                continue
            if self._norm(dependent) == self._norm(dependency):
                issues.append(self._issue(
                    "dependency_self_reference", "An entity cannot depend on itself.",
                    path, "blocking",
                ))
                continue
            missing = [name for name in (dependent, dependency) if not self._find_entity(entities, name)]
            if missing:
                issues.append(self._issue(
                    "dependency_entity_missing",
                    "Both dependency endpoints must exist in entities; missing: " + ", ".join(repr(x) for x in missing),
                    path, "blocking",
                ))
                continue
            edges.append({"subject": dependent, "predicate": "DEPENDS_ON", "object": dependency})
            paths.append(path)
        if not edges:
            return
        local_issues, local_repairs = [], []
        self._check_relationship_evidence(
            edges, evidence, speaker, {}, local_repairs, local_issues,
            memory_type=memory_type,
        )
        for issue in local_issues:
            match = re.search(r"relationships\[(\d+)\]", issue.get("path", ""))
            index = int(match.group(1)) if match else 0
            issue["path"] = paths[index] if index < len(paths) else "metadata.depends_on"
            issue["code"] = "dependency_not_supported_by_evidence"
            issue["message"] = "Source evidence does not support this dependent -> dependency mapping. " + issue.get("message", "")
            issues.append(issue)
        repairs.extend(local_repairs)

    def _inspect_entities(self, entities, issues, repairs):
        for index, entity in enumerate(entities):
            if not isinstance(entity, dict):
                issues.append(self._issue("invalid_entity", "Entity entries must be objects.", f"entities[{index}]", "blocking"))
                continue
            if not isinstance(entity.get("name"), str) or not entity["name"].strip():
                issues.append(self._issue("invalid_entity_name", "Entity name must be a non-empty string.", f"entities[{index}].name", "blocking"))
            if not isinstance(entity.get("type"), str) or not entity["type"].strip():
                issues.append(self._issue("invalid_entity_type", "Entity type must be a non-empty string.", f"entities[{index}].type", "blocking"))
        self._deduplicate_entities(entities, repairs)

    def _inspect_relationships(self, relationships, issues, repairs):
        for index, relation in enumerate(relationships):
            if not isinstance(relation, dict):
                issues.append(self._issue("invalid_relationship", "Relationship entries must be objects.", f"relationships[{index}]", "blocking"))
                continue
            for field_name in ("subject", "predicate", "object"):
                value = relation.get(field_name)
                if not isinstance(value, str) or not value.strip():
                    issues.append(self._issue(
                        f"invalid_relationship_{field_name}",
                        f"Relationship {field_name} must be a non-empty string.",
                        f"relationships[{index}].{field_name}",
                        "blocking",
                    ))
            predicate = relation.get("predicate")
            if isinstance(predicate, str) and predicate.strip():
                canonical = normalize_relationship_predicate(predicate)
                if canonical != predicate:
                    relation["predicate"] = canonical
                    repairs.append(self._repair(
                        "normalize_relationship_predicate",
                        f"relationships[{index}].predicate",
                        predicate, canonical,
                        "Converted the predicate to its canonical form.", "",
                    ))
        self._deduplicate_relationships(relationships, repairs)

    def _ensure_entity(self, entities, name, entity_type, repairs, evidence):
        if self._find_entity(entities, name):
            return
        entity = {"name": str(name).strip(), "type": entity_type or "Concept"}
        entities.append(entity)
        repairs.append(self._repair(
            "add_source_supported_entity", "entities", None, entity,
            "Added an endpoint explicitly referenced by source evidence.", evidence,
        ))

    def _find_entity(self, entities, name):
        normalized = self._norm(name)
        return next((
            entity for entity in entities
            if isinstance(entity, dict)
            and self._norm(entity.get("name")) == normalized
        ), None)

    def _infer_entity_type(self, name, predicate):
        value = str(name or "").strip()
        if self._norm(value) in {"user", "assistant"}:
            return "Person" if self._norm(value) == "user" else "Agent"
        if re.fullmatch(r"\d{1,3}", value) and predicate == "HAS_AGE":
            return "Age"
        if re.search(r"\b\d{4}-\d{2}-\d{2}\b", value):
            return "Date"
        if predicate == "HAS_NAME":
            return "Name"
        if predicate in {"WORKS_AT"}:
            return "Organization"
        if predicate in {"LIVES_IN", "LOCATED_IN"}:
            return "Location"
        if predicate in {"ATTENDED"}:
            return "Event"
        return "Concept"

    def _deduplicate_entities(self, entities, repairs):
        seen = set()
        unique = []
        for entity in entities:
            if not isinstance(entity, dict):
                unique.append(entity)
                continue
            name, entity_type = entity.get("name"), entity.get("type")
            if not isinstance(name, str) or not isinstance(entity_type, str):
                unique.append(entity)
                continue
            key = (self._norm(name), self._norm(entity_type))
            if key in seen:
                repairs.append(self._repair(
                    "remove_duplicate_entity", "entities", entity, None,
                    "Removed an exact normalized duplicate entity.", "",
                ))
                continue
            seen.add(key)
            unique.append(entity)
        entities[:] = unique

    def _deduplicate_relationships(self, relationships, repairs):
        # Map normalized relationship keys to their position in `unique`.
        # A dict is required because inverse normalization may replace an
        # earlier edge regardless of which orientation appeared first.
        seen = {}
        unique = []
        for relation in relationships:
            if not isinstance(relation, dict):
                unique.append(relation)
                continue
            subject, predicate, obj = (
                relation.get("subject"), relation.get("predicate"), relation.get("object")
            )
            if not all(isinstance(value, str) for value in (subject, predicate, obj)):
                unique.append(relation)
                continue
            canonical_predicate = normalize_relationship_predicate(predicate)
            key = (
                self._norm(subject),
                canonical_predicate,
                self._norm(obj),
            )

            # Normalize compositional inverse forms generically:
            # HAS_NAME <-> NAME_OF, HAS_CHILD <-> CHILD_OF, etc.
            # This avoids storing the same directed fact twice in reverse.
            inverse_predicate = None
            if canonical_predicate.startswith("HAS_"):
                inverse_predicate = canonical_predicate[4:] + "_OF"
            elif canonical_predicate.endswith("_OF"):
                inverse_predicate = "HAS_" + canonical_predicate[:-3]
            inverse_key = (
                self._norm(obj),
                inverse_predicate,
                self._norm(subject),
            ) if inverse_predicate else None

            if key in seen:
                repairs.append(self._repair(
                    "remove_duplicate_relationship",
                    "relationships",
                    relation,
                    None,
                    "Removed an exact normalized duplicate relationship.",
                    "",
                ))
                continue
            if inverse_key is not None and inverse_key in seen:
                # Prefer the HAS_X orientation regardless of extraction order.
                if canonical_predicate.startswith("HAS_"):
                    previous_index = seen.pop(inverse_key)
                    previous = unique[previous_index]
                    unique[previous_index] = relation
                    seen[key] = previous_index
                    repairs.append(self._repair(
                        "normalize_inverse_relationship",
                        "relationships",
                        previous,
                        relation,
                        "Kept the canonical HAS_X direction for an inverse X_OF pair.",
                        "",
                    ))
                else:
                    repairs.append(self._repair(
                        "remove_duplicate_relationship",
                        "relationships",
                        relation,
                        None,
                        "Removed an inverse duplicate; the canonical HAS_X direction already exists.",
                        "",
                    ))
                continue
            seen[key] = len(unique)
            unique.append(relation)
        relationships[:] = unique

    @staticmethod
    def _contains_negation(text):
        return bool(re.search(
            r"\b(?:not|no|never|without|cannot|can't|don't|doesn't|isn't|wasn't|won't|didn't|did not|do not|does not)\b",
            text, re.IGNORECASE,
        ))

    @staticmethod
    def _mentioned(name, text):
        value = str(name or "").strip()
        if not value or not text:
            return False
        if value.casefold() in {"user", "the user", "i", "me", "my", "assistant", "the assistant"}:
            return True
        return re.search(
            r"(?<![A-Za-z0-9_])" + re.escape(value) + r"(?![A-Za-z0-9_])",
            text,
            re.IGNORECASE,
        ) is not None

    @staticmethod
    def _norm(value):
        return " ".join(str(value or "").casefold().split())

    @staticmethod
    def _issue(code, message, path, severity):
        return {"code": code, "message": message, "path": path, "severity": severity}

    @staticmethod
    def _repair(rule, path, before, after, reason, evidence):
        return {
            "rule": rule,
            "path": path,
            "before": deepcopy(before),
            "after": deepcopy(after),
            "reason": reason,
            "evidence": evidence,
        }
