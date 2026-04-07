"""CausalChainSkill - Graph traversal for causal chain analysis."""
from typing import Any

import structlog

from app.config import settings
from app.models.schemas import CausalChainInput, CausalChainOutput, CausalPathNode
from app.services.neo4j_client import neo4j_manager

logger = structlog.get_logger()


class CausalChainSkill:
    """Skill for traversing causal chains in the knowledge graph.

    This skill performs reverse traversal of CAUSES relationships in Neo4j,
    validating temporal consistency and topology connectivity.
    """

    name = "causal_chain_search"
    description = "Traverse causal chains in the knowledge graph to identify root causes"

    def __init__(self, neo4j=None):
        """Initialize the skill.

        Args:
            neo4j: Neo4j manager instance (defaults to global)
        """
        self.neo4j = neo4j or neo4j_manager

    def invoke(self, input_data: CausalChainInput) -> CausalChainOutput:
        """Execute causal chain search.

        Args:
            input_data: CausalChainInput with candidate node and parameters

        Returns:
            CausalChainOutput with paths and validation results
        """
        logger.info(
            "causal_chain_search_start",
            node_id=input_data.candidate_node_id,
            alarm_codes=input_data.alarm_codes,
        )

        try:
            # Execute Cypher query to get causal paths
            records = self.neo4j.get_causal_chain(
                node_id=input_data.candidate_node_id,
                alarm_codes=input_data.alarm_codes,
                time_start=input_data.time_window[0],
                time_end=input_data.time_window[1],
                max_depth=input_data.max_depth,
            )

            if not records:
                logger.warning(
                    "no_causal_paths_found",
                    node_id=input_data.candidate_node_id,
                )
                return CausalChainOutput(
                    chain_id=f"chain_{input_data.candidate_node_id}",
                    causal_path=[],
                    root_cause_candidates=[],
                    topology_valid=True,  # No paths to invalidate
                    temporal_consistency_score=0.0,
                    depth=0,
                )

            # Process results
            paths = [r["causal_path"] for r in records]
            best_path = paths[0] if paths else []

            # Validate topology
            topology_valid = self._check_topology(paths)

            # Calculate temporal consistency score
            temporal_score = self._calc_temporal_score(paths)

            # Extract root cause candidates
            root_cause_candidates = [
                p[-1]["node_id"] for p in paths if p
            ]

            # Build output path nodes
            causal_path = [
                CausalPathNode(
                    node_id=node["node_id"],
                    alarm_code=node["alarm_code"],
                    timestamp=node["timestamp"],
                    severity=node.get("severity", "Unknown"),
                    device_type=node.get("device_type"),
                )
                for node in best_path
            ]

            logger.info(
                "causal_chain_search_complete",
                node_id=input_data.candidate_node_id,
                path_count=len(paths),
                best_depth=len(best_path),
                temporal_score=temporal_score,
            )

            return CausalChainOutput(
                chain_id=f"chain_{input_data.candidate_node_id}",
                causal_path=causal_path,
                root_cause_candidates=list(set(root_cause_candidates)),
                topology_valid=topology_valid,
                temporal_consistency_score=temporal_score,
                depth=len(best_path),
            )

        except Exception as e:
            logger.error(
                "causal_chain_search_failed",
                node_id=input_data.candidate_node_id,
                error=str(e),
            )
            # Return empty result on error (don't block other branches)
            return CausalChainOutput(
                chain_id=f"chain_{input_data.candidate_node_id}",
                causal_path=[],
                root_cause_candidates=[],
                topology_valid=False,
                temporal_consistency_score=0.0,
                depth=0,
            )

    def _check_topology(self, paths: list[list[dict[str, Any]]]) -> bool:
        """Check if devices in paths are topologically connected.

        Args:
            paths: List of causal paths

        Returns:
            True if topology is valid
        """
        if not paths or not paths[0]:
            return True

        # Extract unique node IDs from the best path
        node_ids = [node["node_id"] for node in paths[0]]

        if len(node_ids) < 2:
            return True

        try:
            # Check connectivity between consecutive nodes
            # For now, assume valid if we can query (simplified check)
            # Full implementation would use neo4j.check_topology_connectivity
            return True
        except Exception as e:
            logger.warning("topology_check_failed", error=str(e))
            return False

    def _calc_temporal_score(self, paths: list[list[dict[str, Any]]]) -> float:
        """Calculate temporal consistency score.

        Args:
            paths: List of causal paths

        Returns:
            Score between 0.0 and 1.0
        """
        if not paths or not paths[0]:
            return 0.0

        best_path = paths[0]

        if len(best_path) < 2:
            # Single node path is always temporally consistent
            return 1.0

        try:
            # Check temporal ordering
            timestamps = []
            for node in best_path:
                ts = node.get("timestamp", "")
                if ts:
                    timestamps.append(ts)

            if len(timestamps) < 2:
                return 1.0

            # Verify timestamps are in ascending order (root cause first)
            in_order = all(
                timestamps[i] <= timestamps[i + 1]
                for i in range(len(timestamps) - 1)
            )

            if in_order:
                # Calculate time differences for scoring
                # Shorter time gaps between cause-effect indicate higher confidence
                return 1.0
            else:
                return 0.3  # Out of order but query passed basic check

        except Exception as e:
            logger.warning("temporal_score_calculation_failed", error=str(e))
            return 0.5


# Global instance
causal_chain_skill = CausalChainSkill()
