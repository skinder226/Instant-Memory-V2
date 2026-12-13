"""Lazy Groq model initialization.

Importing the save pipeline must not require a configured API key. The key is
validated only when extraction is actually invoked, which keeps tests,
maintenance commands, and non-extraction workflows importable.
"""
from __future__ import annotations

import json
import os
import re
import time
from threading import Lock
from typing import Any

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


class LazyExtractor:
    def __init__(self) -> None:
        self._model: ChatGroq | None = None
        self._lock = Lock()

    def _get_model(self) -> ChatGroq:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GROQ_API_KEY is required to extract memories. "
                    "Set it in your environment before calling extract_memories()."
                )
            self._model = ChatGroq(
                model="openai/gpt-oss-120b",
                api_key=api_key,
                temperature=0.0,
                
            )
        return self._model

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        return self._get_model().invoke(messages, **kwargs)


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
            "merely because both entities occur in the text. Interpret PREFERRED_WHEN_USING as: the subject is the item preferred in the explicitly stated context of using the object (for example, I prefer dark mode when using applications supports Dark Mode -PREFERRED_WHEN_USING-> Applications). Do not reverse that edge or turn it into a dependency. Respect clause boundaries, "
            "speaker, attribution, time, tense, modality, uncertainty, and negation. "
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
