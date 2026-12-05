
from typing import Literal
from datetime import datetime

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


# ==========================================
# ENTITY SCHEMA
# ==========================================

class EntitySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: str


# ==========================================
# RELATIONSHIP SCHEMA
# ==========================================

class RelationshipSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str
    predicate: str
    object: str


# ==========================================
# TIMESPAN SCHEMA
# ==========================================

class TimeSpanSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Time explicitly mentioned by the user
    start: str | None = None
    end: str | None = None


# ==========================================
# VALIDITY SCHEMA
# ==========================================

class ValiditySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Application-managed memory validity
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    is_current: bool = True


# ==========================================
# SOURCE SCHEMA
# ==========================================

class SourceSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker: Literal[
        "user",
        "assistant",
        "system",
    ] = "user"

    timestamp: datetime | None = None
    timestamp_inferred: bool = False
    reliability: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence: str | None = None

    source_type: Literal[
        "conversation",
        "document",
        "tool",
        "observation",
        "external",
    ] = "conversation"

    @field_validator("source_type", mode="before")
    @classmethod
    def normalize_source_type(cls, value):
        if value in ("user", "assistant"):
            return "conversation"
        return value


class EpisodicActionSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order: int = Field(ge=1)
    action: str = Field(min_length=1)
    actor: str | None = None
    event_time: str | None = None


class EpisodicDetailsSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str | None = None
    participants: list[str] = Field(default_factory=list)
    location: str | None = None
    actions: list[EpisodicActionSchema] = Field(default_factory=list)
    outcome: str | None = None
    context: str | None = None
    related_memory_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_action_order(self):
        orders = [action.order for action in self.actions]
        if orders != sorted(set(orders)):
            raise ValueError(
                "Episodic action order values must be unique and ascending."
            )
        return self


class SemanticDetailsSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assertion_status: Literal[
        "explicit",
        "external",
        "inferred",
        "unverified",
    ] = "explicit"
    supporting_evidence: list[str] = Field(default_factory=list)
    related_memory_ids: list[str] = Field(default_factory=list)


class ProcedureBranchSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    condition: str = Field(min_length=1)
    description: str = Field(min_length=1)
    next_step_order: int | None = Field(default=None, ge=1)


class ProcedureDecisionSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    at_step: int = Field(ge=1)
    condition: str = Field(min_length=1)
    branches: list[ProcedureBranchSchema] = Field(min_length=2)


class ProceduralStepSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order: int = Field(ge=1)
    action: str = Field(min_length=1)
    condition: str | None = None
    expected_output: str | None = None
    failure_handling: str | None = None
    alternatives: list[ProcedureBranchSchema] = Field(default_factory=list)


class ProceduralDetailsSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    procedure_id: str | None = None
    name: str | None = None
    purpose: str | None = None
    status: Literal[
        "followed",
        "intended",
        "discussed",
        "suggested",
        "completed",
        "experimental",
        "unverified",
        "unknown",
    ] = "unknown"
    prerequisites: list[str] = Field(default_factory=list)
    inputs: list[str] = Field(default_factory=list)
    steps: list[ProceduralStepSchema] = Field(default_factory=list)
    decision_points: list[ProcedureDecisionSchema] = Field(default_factory=list)
    expected_outputs: list[str] = Field(default_factory=list)
    failure_handling: list[str] = Field(default_factory=list)
    completion_criteria: list[str] = Field(default_factory=list)
    version: int | None = Field(default=None, ge=1)
    related_memory_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_step_order_and_branches(self):
        orders = [step.order for step in self.steps]
        if orders != sorted(set(orders)):
            raise ValueError(
                "Procedural step order values must be unique and ascending."
            )
        known_orders = set(orders)
        for decision in self.decision_points:
            if known_orders and decision.at_step not in known_orders:
                raise ValueError("Decision points must reference an existing step.")
            if any(
                branch.next_step_order is not None
                and known_orders
                and branch.next_step_order not in known_orders
                for branch in decision.branches
            ):
                raise ValueError("Procedure branches must reference existing steps.")
        for step in self.steps:
            if any(
                branch.next_step_order is not None
                and known_orders
                and branch.next_step_order not in known_orders
                for branch in step.alternatives
            ):
                raise ValueError("Step alternatives must reference existing steps.")
        return self


# ==========================================
# UNIVERSAL MEMORY SCHEMA
# ==========================================

class MemorySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Application-generated fields
    memory_id: str
    user_id: str

    # Memory classification
    memory_type: Literal[
        "personal",
        "semantic",
        "episodic",
        "procedural",
        "temporal",
        "task",
    ]

    # Main memory information
    content: str
    summary: str
    category: str

    # Related information
    entities: list[EntitySchema] = Field(default_factory=list)
    relationships: list[RelationshipSchema] = Field(default_factory=list)

    # User-mentioned time period
    timespan: TimeSpanSchema = Field(
        default_factory=TimeSpanSchema
    )

    # Memory quality
    confidence: float = Field(ge=0.0, le=1.0)
    importance: float = Field(ge=0.0, le=1.0)

    stability: Literal[
        "stable",
        "changing",
        "temporary",
        "unknown",
    ]

    reusability: Literal[
        "high",
        "medium",
        "low",
    ]

    # Application-managed validity
    validity: ValiditySchema = Field(
        default_factory=ValiditySchema
    )

    # Origin information
    source: SourceSchema = Field(
        default_factory=SourceSchema
    )

    episodic_details: EpisodicDetailsSchema | None = None
    semantic_details: SemanticDetailsSchema | None = None
    procedural_details: ProceduralDetailsSchema | None = None

    # Additional information
    metadata: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_type_specific_extensions(self):
        extensions = {
            "episodic": self.episodic_details,
            "semantic": self.semantic_details,
            "procedural": self.procedural_details,
        }
        for memory_type, details in extensions.items():
            if details is not None and self.memory_type != memory_type:
                raise ValueError(
                    f"{memory_type}_details can only be used with "
                    f"memory_type={memory_type!r}."
                )
        if self.episodic_details:
            entity_names = {
                entity.name.strip().casefold() for entity in self.entities
            }
            referenced = [
                *self.episodic_details.participants,
                *(
                    [self.episodic_details.location]
                    if self.episodic_details.location
                    else []
                ),
            ]
            if any(
                name.strip().casefold() not in entity_names
                for name in referenced
            ):
                raise ValueError(
                    "Episodic participants and location must be listed as entities."
                )
        return self

    def validate_for_ingestion(self) -> "MemorySchema":
        if self.memory_type == "episodic":
            details = self.episodic_details
            if details is None:
                raise ValueError("Episodic memories require episodic_details.")
            if not any((
                details.event_id,
                details.participants,
                details.location,
                details.actions,
                details.outcome,
                details.context,
                self.timespan.start,
                self.timespan.end,
            )):
                raise ValueError(
                    "Episodic memories require at least one event detail."
                )
        elif self.memory_type == "semantic":
            if self.semantic_details is None:
                raise ValueError("Semantic memories require semantic_details.")
            if not self.relationships:
                raise ValueError(
                    "Semantic memories require at least one "
                    "subject-predicate-object relationship."
                )
        elif self.memory_type == "procedural":
            details = self.procedural_details
            if details is None:
                raise ValueError("Procedural memories require procedural_details.")
            if not details.steps:
                raise ValueError(
                    "Procedural memories require at least one ordered step."
                )
        return self



from typing import Literal
from datetime import datetime, timezone

from pydantic import BaseModel, Field, ConfigDict


# ==========================================
# DATABASE SYNC SCHEMA
# ==========================================

class DatabaseSyncSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "pending",
        "processing",
        "completed",
        "failed",
    ] = "pending"

    error: str | None = None

    synced_at: datetime | None = None


# ==========================================
# OUTBOX SCHEMA
# ==========================================

class OutboxSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Related memory
    memory_id: str

    # Database synchronization status
    pinecone: DatabaseSyncSchema = Field(
        default_factory=DatabaseSyncSchema
    )

    neo4j: DatabaseSyncSchema = Field(
        default_factory=DatabaseSyncSchema
    )

    # Outbox timestamps
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
