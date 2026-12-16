from typing import Any
from copy import deepcopy
from uuid import uuid4
from datetime import datetime, timezone

from ..identity_resolution import assign_typed_identity
from ..schema import MemorySchema


class MemoryFactory:

    @classmethod
    def create(cls, data: dict[str, Any]) -> MemorySchema:
        if not isinstance(data, dict):
            raise TypeError("Memory data must be a dictionary.")

        return MemorySchema.model_validate(data)

    @classmethod
    def to_documents(
        cls,
        memories: list[dict[str, Any]],
        user_id: str,
        speaker: str,
    ) -> list[dict[str, Any]]:
        if not isinstance(memories, list):
            raise TypeError("memories must be a list.")

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("A valid user_id is required.")

        documents = []

        for original in memories:
            item = deepcopy(original)
            # Typed identities are stable across separate observations. The
            # memory_id below remains unique for each source/provenance record.
            item = assign_typed_identity(item, user_id=user_id.strip())

            # Preserve a caller-assigned id for idempotent recovery retries.
            # Normal ingestion still receives a fresh source-record identity.
            memory_id = item.get("memory_id")
            item["memory_id"] = str(memory_id) if memory_id else str(uuid4())
            item["user_id"] = user_id.strip()
            recorded_at = datetime.now(timezone.utc)
            item["validity"] = {
                "valid_from": recorded_at,
                "valid_until": None,
                "is_current": True,
            }
            source = item.get("source")
            if source is None:
                source = {}
            if not isinstance(source, dict):
                raise TypeError("Memory source must be a dictionary.")
            source["speaker"] = speaker
            if source.get("timestamp") is None:
                source["timestamp"] = recorded_at
                source["timestamp_inferred"] = True
            item["source"] = source

            memory = cls.create(item)
            memory.validate_for_ingestion()
            documents.append(memory.model_dump(mode="python"))

        return documents
