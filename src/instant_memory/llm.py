"""Lazy NVIDIA NIM model initialization for memory extraction.

The provider is OpenAI-compatible. Importing the save pipeline does not require
an API key; credentials are checked only when an LLM request is made.
"""
from __future__ import annotations

import json
import os
import re
import time
from threading import Lock
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from .diagnostics import timed_stage

load_dotenv()


class LazyExtractor:
    """Thread-safe, lazily initialized NVIDIA NIM chat model."""

    DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
    DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"

    def __init__(self) -> None:
        self._model: ChatOpenAI | None = None
        self._lock = Lock()

    def _get_model(self) -> ChatOpenAI:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model

            # Keep the requested project-specific key name. NVIDIA_API_KEY is
            # accepted as a conventional fallback, but Groq credentials are
            # never used for this provider.
            api_key = os.getenv("Mem_llm_Api") or os.getenv("NVIDIA_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Mem_llm_Api is required for NVIDIA NIM memory extraction. "
                    "Set Mem_llm_Api in your .env file or environment."
                )

            model_name = (
                os.getenv("MEM_LLM_MODEL") or self.DEFAULT_MODEL
            ).strip()
            base_url = (
                os.getenv("MEM_LLM_BASE_URL") or self.DEFAULT_BASE_URL
            ).strip()

            self._model = ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=0.0,
                timeout=float(os.getenv("MEM_LLM_TIMEOUT_SECONDS", "45")),
                # Retry policy lives in the bounded verification/discovery loops
                # below. SDK retries here would multiply those attempts.
                max_retries=0,
                # NVIDIA documents JSON mode for Nemotron 3.5 Lightning.
                # Thinking is disabled so reasoning tokens cannot consume the
                # output budget or appear before the JSON payload.
                model_kwargs={"response_format": {"type": "json_object"}},
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False}
                },
            )
        return self._model

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        model = self._get_model()
        with timed_stage("NVIDIA NIM request", detail="Waiting for model response"):
            return model.invoke(messages, **kwargs)


Extractor = LazyExtractor()



def verify_relationship_evidence(
    evidence: str,
    speaker: str,
    memory_type: str,
    relationships: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Semantically ground extracted claims against the original input.

    The model call and response parsing are retried together because transient
    provider failures and malformed model output must not permanently reject a
    valid memory after a single attempt.
    """
    if not relationships:
        return []

    payload = {
        "speaker": speaker,
        "memory_type": memory_type,
        "source_evidence": evidence,
        "claims": [
            {
                "index": index,
                "subject": relation.get("subject"),
                "predicate": relation.get("predicate"),
                "object": relation.get("object"),
            }
            for index, relation in enumerate(relationships)
        ],
    }
    messages = [
        (
            "system",
            "You are a strict evidence-grounding verifier for an AI memory system. "
            "Check whether each complete subject-predicate-object claim is entailed "
            "by the supplied source evidence. This is semantic entailment, not keyword "
            "matching. Understand paraphrases, ordinary spelling and grammar errors, "
            "aliases, inflections, and equivalent wording. Do not infer a relation "
            "Respect clause boundaries, speaker, attribution, time, tense, modality, "
            "uncertainty, and negation. Determine the grammatical and semantic roles "
            "for each claim, not merely whether its entities occur in the source. "
            "Preserve the source's agent, action, patient, recipient, instrument, "
            "purpose, and contextual roles. Do not promote an object or modifier "
            "into the subject of an additional claim unless the source independently "
            "entails that claim. "
            "Also recognize genuinely omitted subjects when the source language or conversational "
            "context licenses them, using the supplied speaker to resolve first-person ellipsis; "
            "do not treat every imperative or fragment as a user assertion. "
            "A claim is supported only when the source entails that exact relationship "
            "with the same polarity and relevant time scope. If contradicted, return "
            "contradicted. If unclear, return insufficient. Never use world knowledge. "
            'Return ONLY JSON: {"results":[{"index":0,"verdict":"supported|contradicted|'
            'insufficient","evidence_quote":"exact verbatim source substring or empty",'
            '"reason":"short explanation"}]}. For supported claims, evidence_quote MUST '
            "be copied verbatim from source_evidence and be the shortest span that "
            "demonstrates the relationship. Return exactly one result per claim index."
        ),
        ("human", json.dumps(payload, ensure_ascii=False)),
    ]

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = Extractor.invoke(messages)
            content = response.content if hasattr(response, "content") else response
            if isinstance(content, list):
                content = "".join(
                    item.get("text", "") if isinstance(item, dict) else str(item)
                    for item in content
                )
            if not isinstance(content, str):
                raise ValueError("Verifier returned a non-text response.")

            cleaned = content.strip()
            cleaned = re.sub(
                r"^\s*```(?:json)?\s*|\s*```$",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
            json_start = cleaned.find("{")
            if json_start < 0:
                raise ValueError("Verifier response did not contain a JSON object.")

            decoded, _ = json.JSONDecoder().raw_decode(cleaned[json_start:])
            results = decoded.get("results") if isinstance(decoded, dict) else decoded
            if not isinstance(results, list) or len(results) != len(relationships):
                raise ValueError("Verifier returned an incomplete result set.")

            by_index = {
                item.get("index"): item
                for item in results
                if isinstance(item, dict) and isinstance(item.get("index"), int)
            }
            expected_indexes = set(range(len(relationships)))
            if set(by_index) != expected_indexes:
                raise ValueError("Verifier returned missing or duplicate claim indexes.")

            ordered = [by_index[index] for index in range(len(relationships))]
            for item in ordered:
                if item.get("verdict") not in {
                    "supported", "contradicted", "insufficient"
                }:
                    raise ValueError("Verifier returned an unknown claim verdict.")
                if not isinstance(item.get("evidence_quote", ""), str):
                    raise ValueError("Verifier returned a non-text evidence quote.")
            return ordered
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2 ** attempt))

    raise RuntimeError(
        "Relationship evidence verification failed after 3 attempts: "
        f"{type(last_error).__name__}: {last_error}"
    ) from last_error


def discover_missing_entities(
    evidence: str,
    speaker: str,
    memory_type: str,
    existing_entities: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Find source-mentioned concepts/entities omitted from the initial extraction.

    The output is only a proposal. MemoryIntegrityEngine independently checks
    that every proposed name occurs in the source before adding it.
    """
    if not evidence.strip():
        return []
    payload = {
        "source_evidence": evidence,
        "speaker": speaker,
        "memory_type": memory_type,
        "existing_entities": existing_entities,
    }
    messages = [
        ("system",
         "You extract graph entities from one memory source statement. Identify "
         "the meaningful named things or concepts explicitly mentioned in the "
         "source that are missing from existing_entities and are needed to "
         "represent its explicit relationships. Include contextual complements "
         "and purposes (for example, a technology and the development domain it "
         "is used for), and the object of a preference or the context in which "
         "it applies. Do not add generic grammatical words, broad categories, "
         "implied entities, or anything based on world knowledge. Preserve the "
         "source wording as concise entity names. Do not repeat existing entities. "
         "Entity type should be a concise open-vocabulary label such as "
         "ProgrammingLanguage, Concept, Organization, Person, or Application. "
         "Return ONLY JSON: "
         '{"entities":[{"name":"source-grounded entity name","type":"entity type"}]}. '
         "Return an empty array when no additional entity is needed."),
        ("human", json.dumps(payload, ensure_ascii=False)),
    ]
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = Extractor.invoke(messages)
            content = response.content if hasattr(response, "content") else response
            if isinstance(content, list):
                content = "".join(
                    item.get("text", "") if isinstance(item, dict) else str(item)
                    for item in content
                )
            if not isinstance(content, str):
                raise ValueError("Entity discovery returned non-text output.")
            cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.I)
            start = cleaned.find("{")
            if start < 0:
                raise ValueError("Entity discovery returned no JSON object.")
            decoded, _ = json.JSONDecoder().raw_decode(cleaned[start:])
            proposed = decoded.get("entities") if isinstance(decoded, dict) else None
            if not isinstance(proposed, list):
                raise ValueError("Entity discovery response has no entities array.")
            allowed_existing = {
                str(item.get("name", "")).casefold()
                for item in existing_entities if isinstance(item, dict)
            }
            result = []
            seen = set(allowed_existing)
            for index, item in enumerate(proposed):
                if not isinstance(item, dict):
                    raise ValueError(f"Entity discovery item {index} is not an object.")
                name, entity_type = item.get("name"), item.get("type")
                if (
                    not isinstance(name, str) or not name.strip()
                    or not isinstance(entity_type, str) or not entity_type.strip()
                ):
                    raise ValueError(f"Entity discovery item {index} requires name and type.")
                name, entity_type = name.strip(), entity_type.strip()
                key = name.casefold()
                if key not in seen:
                    seen.add(key)
                    result.append({"name": name, "type": entity_type})
            return result
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(
        "Dynamic entity discovery failed after 3 attempts: "
        f"{type(last_error).__name__}: {last_error}"
    ) from last_error


def discover_missing_relationships(
    evidence: str,
    speaker: str,
    memory_type: str,
    entities: list[dict[str, Any]],
    existing_relationships: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Discover explicit but omitted edges between already-extracted entities.

    This proposes edges only. The integrity engine subsequently verifies every
    proposed edge against the original evidence before persistence.
    """
    if not evidence.strip() or len(entities) < 2:
        return []
    payload = {
        "source_evidence": evidence,
        "speaker": speaker,
        "memory_type": memory_type,
        "entities": entities,
        "existing_relationships": existing_relationships,
    }
    messages = [
        ("system",
         "You are a relationship-completion extractor for a memory knowledge graph. "
         "Find every additional direct subject-predicate-object relationship that is "
         "EXPLICITLY expressed by the source but missing from existing_relationships. "
         "This applies to all memory types and any meaningful predicate; do not use "
         "a fixed predicate vocabulary. Consider contextual, temporal, causal, "
         "participation, ownership, preference, usage, and entity-to-entity links. "
         "Do not create an edge merely because entities co-occur or because a relation "
         "is plausible from world knowledge. Preserve grammatical actor, direction, "
         "negation, attribution, modality, tense, and clause boundaries. Do not attach "
         "everything to the speaker. Use only exact entity names supplied in entities "
         "as endpoints; do not invent or rename entities. Do not repeat existing edges. "
         "Return ONLY JSON in this shape: "
         '{"relationships":[{"subject":"exact entity name","predicate":"CANONICAL_UPPER_SNAKE_CASE","object":"exact entity name"}]}. '
         "If no additional relationship is directly supported, return an empty array."),
        ("human", json.dumps(payload, ensure_ascii=False)),
    ]
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = Extractor.invoke(messages)
            content = response.content if hasattr(response, "content") else response
            if isinstance(content, list):
                content = "".join(
                    item.get("text", "") if isinstance(item, dict) else str(item)
                    for item in content
                )
            if not isinstance(content, str):
                raise ValueError("Relationship discovery returned non-text output.")
            cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.I)
            start = cleaned.find("{")
            if start < 0:
                raise ValueError("Relationship discovery returned no JSON object.")
            decoded, _ = json.JSONDecoder().raw_decode(cleaned[start:])
            proposed = decoded.get("relationships") if isinstance(decoded, dict) else None
            if not isinstance(proposed, list):
                raise ValueError("Relationship discovery response has no relationships array.")
            allowed = {str(item.get("name", "")).casefold(): item.get("name")
                       for item in entities if isinstance(item, dict) and item.get("name")}
            existing = {
                (str(r.get("subject", "")).casefold(),
                 str(r.get("predicate", "")).upper(),
                 str(r.get("object", "")).casefold())
                for r in existing_relationships if isinstance(r, dict)
            }
            result = []
            seen = set(existing)
            for index, item in enumerate(proposed):
                # Models may add evidence/confidence/explanation fields even
                # when the requested triple is present. Those fields are not
                # part of the graph edge and must not invalidate the whole
                # discovery response.
                if not isinstance(item, dict):
                    raise ValueError(
                        f"Relationship discovery item {index} is not an object."
                    )
                required = {"subject", "predicate", "object"}
                if not required.issubset(item):
                    missing = sorted(required.difference(item))
                    raise ValueError(
                        f"Relationship discovery item {index} is missing fields: {missing}."
                    )

                raw_subject = item.get("subject")
                raw_object = item.get("object")
                raw_predicate = item.get("predicate")
                if not all(isinstance(value, str) and value.strip()
                           for value in (raw_subject, raw_object, raw_predicate)):
                    raise ValueError(
                        f"Relationship discovery item {index} has an empty or non-text endpoint/predicate."
                    )

                subject = allowed.get(raw_subject.strip().casefold())
                obj = allowed.get(raw_object.strip().casefold())
                predicate = re.sub(
                    r"[^A-Z0-9]+", "_", raw_predicate.strip().upper()
                ).strip("_")
                if not subject or not obj or not re.fullmatch(r"[A-Z][A-Z0-9_]*", predicate):
                    raise ValueError(
                        f"Relationship discovery item {index} used an unknown endpoint "
                        "or invalid predicate."
                    )
                key = (subject.casefold(), predicate, obj.casefold())
                if key not in seen:
                    seen.add(key)
                    result.append({"subject": subject, "predicate": predicate, "object": obj})
            return result
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                # A malformed model response is an output-contract failure,
                # not a reason to resend the identical prompt. Give the model
                # its prior response and a bounded, schema-focused correction.
                if isinstance(exc, ValueError) and isinstance(content, str):
                    messages = [
                        *messages,
                        ("assistant", content),
                        (
                            "human",
                            "Your previous response could not be parsed: "
                            f"{exc}. Return corrected JSON only, using exactly "
                            '{"relationships":[{"subject":"exact supplied entity name",'
                            '"predicate":"CANONICAL_UPPER_SNAKE_CASE",'
                            '"object":"exact supplied entity name"}]}. '
                            "Each relationship must contain these three required "
                            "string fields. You may not add other fields. If no "
                            "additional supported relationship exists, return "
                            '{"relationships":[]}. Do not invent endpoints.',
                        ),
                    ]
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(
        "Dynamic relationship discovery failed after 3 attempts: "
        f"{type(last_error).__name__}: {last_error}"
    ) from last_error
