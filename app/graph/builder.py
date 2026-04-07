"""LangGraph builder for LATS-based fault location workflow."""
from typing import Any

import structlog
from langgraph.graph import END, StateGraph
from langgraph.constants import Send

from app.config import settings
from app.graph.nodes import (
    aggregate_results,
    case_retrieval_node,
    causal_chain_node,
    compress_alarms,
    select_candidates,
)
from app.graph.state import FaultLocationState

logger = structlog.get_logger()


def build_agent() -> StateGraph:
    """Build the LATS fault location agent.

    Constructs a StateGraph with the following structure:

        compress -> select_candidates -> [parallel]
                                              |
                              causal_chain_skill (Map for each candidate)
                                              |
                              retrieval_skill (Single vector search)
                                              |
                                         [join]
                                              |
                                        aggregate -> END

    Returns:
        Compiled StateGraph ready for invocation
    """
    logger.info("building_lats_agent")

    # Create the state graph
    builder = StateGraph(FaultLocationState)

    # Add nodes
    builder.add_node("compress", compress_alarms)
    builder.add_node("select_candidates", select_candidates)
    builder.add_node("causal_skill", causal_chain_node)
    builder.add_node("retrieval_skill", case_retrieval_node)
    builder.add_node("aggregate", aggregate_results)

    # Define edges
    # Entry point
    builder.set_entry_point("compress")

    # Sequential: compress -> select_candidates
    builder.add_edge("compress", "select_candidates")

    # Parallel branching from select_candidates
    def route_to_parallel(state: dict[str, Any]) -> list[Send]:
        """Route to parallel skill invocations.

        Creates Send objects for:
        1. Causal chain analysis for each candidate node (Map)
        2. Case retrieval (single call)

        Args:
            state: Current state with candidate_nodes and compressed_alarms

        Returns:
            List of Send commands
        """
        candidate_nodes = state.get("candidate_nodes", [])
        compressed = state.get("compressed_alarms", {})
        time_window = (
            compressed.get("time_window", {}).get("start", ""),
            compressed.get("time_window", {}).get("end", ""),
        )

        sends = []

        # Map: Send to causal_skill for each candidate
        for node in candidate_nodes:
            sends.append(
                Send(
                    "causal_skill",
                    {
                        "candidate_node_id": node["id"],
                        "alarm_codes": node.get("alarms", []),
                        "time_window": time_window,
                    },
                )
            )

        # Single: Send to retrieval_skill
        sends.append(
            Send(
                "retrieval_skill",
                {"compressed_alarms": compressed, "filters": state.get("filters")},
            )
        )

        logger.info(
            "routing_to_parallel",
            candidate_count=len(candidate_nodes),
            total_sends=len(sends),
        )

        return sends

    # Conditional edges from select_candidates to parallel skills
    builder.add_conditional_edges("select_candidates", route_to_parallel)

    # Join: Both skills must complete before aggregate
    builder.add_edge(["causal_skill", "retrieval_skill"], "aggregate")

    # End: aggregate -> END
    builder.add_edge("aggregate", END)

    # Compile the graph
    compiled = builder.compile()

    logger.info("lats_agent_built")

    return compiled


def get_agent_graphviz() -> str:
    """Generate a Graphviz representation of the agent workflow.

    Returns:
        Mermaid diagram string
    """
    return """
    ```mermaid
    graph TD
        Start([Start]) --> Compress[compress_alarms]
        Compress --> Select[select_candidates]
        Select --> Parallel{Parallel}

        Parallel -->|Map| Causal1[causal_skill: Node 1]
        Parallel -->|Map| Causal2[causal_skill: Node 2]
        Parallel -->|...| CausalN[causal_skill: Node N]
        Parallel -->|Single| Retrieval[retrieval_skill]

        Causal1 --> Join[Join]
        Causal2 --> Join
        CausalN --> Join
        Retrieval --> Join

        Join --> Aggregate[aggregate_results]
        Aggregate --> End([End])

        style Parallel fill:#f9f,stroke:#333,stroke-width:2px
        style Join fill:#f9f,stroke:#333,stroke-width:2px
    ```
    """


# Global compiled agent instance
_agent = None


def get_agent() -> StateGraph:
    """Get or create the compiled agent singleton.

    Returns:
        Compiled StateGraph
    """
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent
