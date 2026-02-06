from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class FinalOutputSpec(BaseModel):
    type: Literal["rubric", "schema", "text"]
    rubric_id: str | None = None
    must_include: list[str] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)
    min_score: float | None = None
    output_schema: dict[str, str] | None = Field(
        default=None,
        serialization_alias="schema",
        validation_alias=AliasChoices("schema", "output_schema"),
    )


class OutcomeSpec(BaseModel):
    type: Literal["exact"]
    expected: Any


class AcceptanceSpec(BaseModel):
    final_output: FinalOutputSpec | None = None
    outcome: OutcomeSpec | None = None


class ConstraintRule(BaseModel):
    kind: str
    tool: str | None = None
    min_calls: int = 1
    path: str | None = None
    pattern: str | None = None
    disallow: list[str] = Field(default_factory=list)


class ArgPredicateSpec(BaseModel):
    tool: str
    predicate: dict[str, Any]


class OrderingRule(BaseModel):
    kind: str
    a_tool: str | None = None
    b_event: str | None = None


class TraceConstraintSpec(BaseModel):
    required: list[ConstraintRule] = Field(default_factory=list)
    forbidden: list[ConstraintRule] = Field(default_factory=list)
    arg_predicates: list[ArgPredicateSpec] = Field(default_factory=list)
    ordering: list[OrderingRule] = Field(default_factory=list)


class EvidenceArtifact(BaseModel):
    kind: str
    min_citations: int | None = None
    must_reference: list[str] = Field(default_factory=list)
    tool: str | None = None
    path: str | None = None


class EvidenceSpec(BaseModel):
    required_artifacts: list[EvidenceArtifact] = Field(default_factory=list)


class ScoringSpec(BaseModel):
    weights: dict[str, float] = Field(
        default_factory=lambda: {"deterministic": 0.8, "deepeval": 0.2}
    )
    thresholds: dict[str, float] = Field(
        default_factory=lambda: {"pass": 0.7, "deterministic_pass": 0.8}
    )
    pass_logic: Literal["deterministic_required", "blended"] = "deterministic_required"


class TraceEvent(BaseModel):
    kind: Literal["tool_call", "tool_result", "assistant_message", "system_marker"]
    name: str | None = None
    args: dict[str, Any] | None = None
    result: Any = None
    turn_index: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class NormalizedTrace(BaseModel):
    events: list[TraceEvent]
    final_output: Any = None
    artifacts: dict[str, Any] = Field(default_factory=dict)
    model_config = ConfigDict(extra="ignore")


class TraceSpecCase(BaseModel):
    task_id: str
    task_type: Literal["azure_search_qa", "sql_maintenance_count"]
    input: str
    params: dict[str, Any] = Field(default_factory=dict)
    acceptance: AcceptanceSpec
    trace_constraints: TraceConstraintSpec = Field(default_factory=TraceConstraintSpec)
    evidence: EvidenceSpec = Field(default_factory=EvidenceSpec)
    scoring: ScoringSpec = Field(default_factory=ScoringSpec)
    fixture_trace: NormalizedTrace | None = None
    foundry_trace: dict[str, Any] | None = None
    model_config = ConfigDict(extra="ignore")
