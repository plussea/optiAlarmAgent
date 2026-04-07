"""LangGraph state definitions for fault location."""
from typing import Annotated, Any

from typing_extensions import TypedDict

from app.models.schemas import (
    CausalChainOutput,
    CaseRetrievalOutput,
    CompressedAlarm,
)


def merge_lists(left: list[Any], right: list[Any]) -> list[Any]:
    """Merge two lists by concatenation."""
    return left + right


class FaultLocationState(TypedDict, total=False):
    """State for LATS fault location workflow.

    This TypedDict defines the schema for the LangGraph state.
    Fields are optional (total=False) to allow incremental updates.

    The causal_chains field uses Annotated with merge_lists to automatically
    combine results from parallel branches.
    """

    # Input layer
    raw_alarms: dict[str, Any]
    """Original alarm input from user."""

    compressed_alarms: dict[str, Any] | None
    """Compressed and aggregated alarms."""

    # Tree search layer (branching)
    candidate_nodes: list[dict[str, Any]]
    """Candidate nodes selected for causal analysis."""

    causal_chains: Annotated[list[dict[str, Any]], merge_lists]
    """Results from parallel causal chain traversals.

    Uses merge_lists reducer to combine outputs from multiple branches.
    """

    # Knowledge enhancement layer
    similar_cases: list[dict[str, Any]]
    """Similar historical cases retrieved via vector search."""

    # Output layer
    root_cause: str
    """Identified root cause device ID."""

    reasoning: str
    """Explanation of the reasoning process."""

    confidence: str
    """Confidence level: 'high', 'medium', or 'low'."""

    session_id: str
    """Unique session identifier for case recycling."""

    # Extended output (optional)
    alternative_cause: dict[str, Any] | None
    """Alternative root cause if confidence is not high."""

    recommended_actions: list[str]
    """Recommended actions for resolution."""


# Type aliases for node inputs/outputs
CompressOutput = dict[str, Any]
SelectCandidatesOutput = dict[str, list[dict[str, Any]]]
AggregateOutput = dict[str, Any]
