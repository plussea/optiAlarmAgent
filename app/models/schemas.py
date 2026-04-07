"""Pydantic schemas for input/output validation."""
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator
from typing_extensions import TypedDict


class AlarmItem(BaseModel):
    """Single alarm item."""

    device_id: str = Field(description="Device ID where alarm occurred")
    alarm_code: str = Field(description="Alarm code/type")
    timestamp: str = Field(description="ISO8601 timestamp")
    severity: Literal["Critical", "Major", "Minor", "Warning"] = Field(
        description="Alarm severity"
    )
    device_type: str | None = Field(default=None, description="Type of device")
    location: str | None = Field(default=None, description="Physical location")
    description: str | None = Field(default=None, description="Alarm description")


class CompressedEvent(BaseModel):
    """Compressed alarm event."""

    device_id: str = Field(description="Primary device ID")
    primary_alarm: str = Field(description="Primary alarm code")
    secondary_alarms: list[str] = Field(default_factory=list, description="Secondary alarms")
    timestamp_range: tuple[str, str] = Field(description="Start and end timestamps")
    severity: Literal["Critical", "Major", "Minor", "Warning"] = Field(description="Severity")
    location_hint: str | None = Field(default=None, description="Topology location hint")


class CompressedAlarm(BaseModel):
    """Compressed alarm summary."""

    summary_text: str = Field(description="Human-readable summary")
    time_window: dict[str, str] = Field(description="Start and end ISO8601 timestamps")
    events: list[CompressedEvent] = Field(default_factory=list, description="Compressed events")
    total_devices_affected: int = Field(default=0, description="Number of affected devices")


class FaultLocationState(TypedDict):
    """LangGraph state for fault location.

    Uses TypedDict with total=False to allow incremental updates.
    """

    # Input
    raw_alarms: dict[str, Any]
    compressed_alarms: dict[str, Any] | None

    # Tree search layer
    candidate_nodes: list[dict[str, Any]]
    causal_chains: Annotated[list[dict[str, Any]], lambda x, y: x + y]

    # Knowledge enhancement layer
    similar_cases: list[dict[str, Any]]

    # Output
    root_cause: str
    reasoning: str
    confidence: Literal["high", "medium", "low"]
    session_id: str


class AlarmInput(BaseModel):
    """Input for fault location request."""

    alarms: list[AlarmItem] = Field(description="List of raw alarms")
    region: str | None = Field(default=None, description="Optional region filter")
    device_type: str | None = Field(default=None, description="Optional device type filter")


class LocationResponse(BaseModel):
    """Response from fault location."""

    root_cause: dict[str, Any] = Field(description="Root cause details")
    confidence: Literal["high", "medium", "low"] = Field(description="Confidence level")
    reasoning: str = Field(description="Reasoning explanation")
    session_id: str = Field(description="Session ID for case recycling")
    causal_chains: list[dict[str, Any]] | None = Field(
        default=None, description="Causal chain details (optional)"
    )
    similar_cases: list[dict[str, Any]] | None = Field(
        default=None, description="Similar historical cases (optional)"
    )
    alternative_cause: dict[str, Any] | None = Field(
        default=None, description="Alternative cause if confidence is medium/low"
    )
    recommended_actions: list[str] | None = Field(
        default=None, description="Recommended actions"
    )


class CausalChainInput(BaseModel):
    """Input for causal chain skill."""

    candidate_node_id: str = Field(description="Candidate node ID to start from")
    alarm_codes: list[str] = Field(description="Alarm codes at this node")
    time_window: tuple[str, str] = Field(description="Start and end ISO8601 timestamps")
    max_depth: int = Field(default=3, ge=1, le=5, description="Maximum traversal depth")


class CausalPathNode(BaseModel):
    """Node in causal path."""

    node_id: str = Field(description="Node ID")
    alarm_code: str = Field(description="Alarm code")
    timestamp: str = Field(description="ISO8601 timestamp")
    severity: str = Field(description="Severity level")
    device_type: str | None = Field(default=None, description="Device type")


class CausalChainOutput(BaseModel):
    """Output from causal chain skill."""

    chain_id: str = Field(description="Unique chain identifier")
    causal_path: list[CausalPathNode] = Field(default_factory=list, description="Path nodes")
    root_cause_candidates: list[str] = Field(
        default_factory=list, description="Possible root cause node IDs"
    )
    topology_valid: bool = Field(default=False, description="Topology validation result")
    temporal_consistency_score: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Temporal consistency score"
    )
    depth: int = Field(default=0, description="Chain depth")


class CaseRetrievalInput(BaseModel):
    """Input for case retrieval skill."""

    compressed_alarm_text: str = Field(description="Compressed alarm description")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results to return")
    filters: dict[str, Any] | None = Field(default=None, description="Optional filters")


class RetrievedCase(BaseModel):
    """Retrieved historical case."""

    case_id: str = Field(description="Case ID")
    root_cause: str = Field(description="Root cause from the case")
    similarity: float = Field(ge=0.0, le=1.0, description="Similarity score")
    description: str | None = Field(default=None, description="Case description")
    feedback_type: str | None = Field(default=None, description="Original feedback type")


class CaseRetrievalOutput(BaseModel):
    """Output from case retrieval skill."""

    cases: list[RetrievedCase] = Field(default_factory=list, description="Retrieved cases")
    pattern_summary: str | None = Field(default=None, description="Pattern summary from clustering")
    confidence_distribution: list[float] = Field(
        default_factory=list, description="Similarity score distribution"
    )


class CaseRecycleInput(BaseModel):
    """Input for case recycle skill."""

    session_id: str | None = Field(default=None, description="Session ID to retrieve context")
    context: dict[str, Any] | None = Field(default=None, description="Direct context (optional)")
    feedback_type: Literal["success", "false_positive", "false_negative", "partial"] = Field(
        description="Feedback type"
    )
    operator_notes: str = Field(default="", description="Operator notes")
    actual_root_cause: str | None = Field(
        default=None, description="Actual root cause (required for false_negative/partial)"
    )
    tags: list[str] = Field(default_factory=list, description="Custom tags")

    @field_validator("actual_root_cause")
    @classmethod
    def validate_actual_root(cls, v: str | None, info: Any) -> str | None:
        """Validate actual_root_cause is provided for negative feedback."""
        data = info.data
        feedback_type = data.get("feedback_type")
        if feedback_type in ["false_negative", "partial"] and not v:
            raise ValueError("actual_root_cause is required for false_negative and partial feedback")
        return v


class CaseRecycleOutput(BaseModel):
    """Output from case recycle skill."""

    status: Literal["stored", "queued", "failed"] = Field(description="Storage status")
    case_id: str | None = Field(default=None, description="Created case ID")
    message: str = Field(description="Status message")
    embedding_status: bool = Field(default=False, description="Whether embedding was generated")
