"""CaseRetrievalSkill - Vector similarity search for historical cases."""
from typing import Any

import structlog

from app.config import settings
from app.models.schemas import (
    CaseRetrievalInput,
    CaseRetrievalOutput,
    RetrievedCase,
)
from app.services.embedding import embedding_service
from app.services.neo4j_client import neo4j_manager

logger = structlog.get_logger()


class CaseRetrievalSkill:
    """Skill for retrieving similar historical cases using vector search.

    This skill uses Neo4j's vector index to find semantically similar
    cases based on alarm patterns.
    """

    name = "case_retrieval"
    description = "Retrieve similar historical cases using vector similarity"

    def __init__(self, neo4j=None, embedding=None):
        """Initialize the skill.

        Args:
            neo4j: Neo4j manager instance (defaults to global)
            embedding: Embedding service instance (defaults to global)
        """
        self.neo4j = neo4j or neo4j_manager
        self.embedding = embedding or embedding_service

    def invoke(self, input_data: CaseRetrievalInput) -> CaseRetrievalOutput:
        """Execute case retrieval.

        Args:
            input_data: CaseRetrievalInput with query text and parameters

        Returns:
            CaseRetrievalOutput with similar cases
        """
        logger.info(
            "case_retrieval_start",
            text_length=len(input_data.compressed_alarm_text),
            top_k=input_data.top_k,
        )

        try:
            # Generate embedding for the query text
            query_embedding = self.embedding.embed_query(
                input_data.compressed_alarm_text
            )

            # Search similar cases in Neo4j
            records = self.neo4j.vector_search_cases(
                embedding=query_embedding,
                top_k=input_data.top_k,
                filters=input_data.filters,
                similarity_threshold=settings.case_similarity_threshold,
            )

            if not records:
                logger.warning("no_similar_cases_found")
                return CaseRetrievalOutput(
                    cases=[],
                    pattern_summary=None,
                    confidence_distribution=[],
                )

            # Convert to RetrievedCase objects
            cases = [
                RetrievedCase(
                    case_id=r["case_id"],
                    root_cause=r.get("actual_root_cause") or r.get("root_cause", ""),
                    similarity=r["similarity"],
                    description=r.get("description"),
                    feedback_type=r.get("feedback_type"),
                )
                for r in records
            ]

            # Extract similarity distribution
            confidence_distribution = [c.similarity for c in cases]

            # Generate pattern summary
            pattern_summary = self._generate_pattern_summary(cases)

            logger.info(
                "case_retrieval_complete",
                case_count=len(cases),
                avg_similarity=sum(confidence_distribution) / len(confidence_distribution)
                if confidence_distribution
                else 0,
            )

            return CaseRetrievalOutput(
                cases=cases,
                pattern_summary=pattern_summary,
                confidence_distribution=confidence_distribution,
            )

        except Exception as e:
            logger.error("case_retrieval_failed", error=str(e))
            # Return empty result on error
            return CaseRetrievalOutput(
                cases=[],
                pattern_summary=None,
                confidence_distribution=[],
            )

    def _generate_pattern_summary(self, cases: list[RetrievedCase]) -> str | None:
        """Generate summary of patterns in retrieved cases.

        Args:
            cases: List of retrieved cases

        Returns:
            Pattern summary string or None
        """
        if not cases:
            return None

        # Count root cause occurrences
        root_cause_counts: dict[str, int] = {}
        for case in cases:
            rc = case.root_cause
            root_cause_counts[rc] = root_cause_counts.get(rc, 0) + 1

        # Find most common root cause
        if root_cause_counts:
            most_common = max(root_cause_counts.items(), key=lambda x: x[1])
            percentage = (most_common[1] / len(cases)) * 100

            if percentage >= 60:
                return (
                    f"{percentage:.0f}% of similar cases have root cause: {most_common[0]}"
                )
            elif len(root_cause_counts) > 1:
                return (
                    f"Multiple root causes found: "
                    f"{', '.join(f'{k}({v})' for k, v in list(root_cause_counts.items())[:3])}"
                )

        return None

    def retrieve_by_session(
        self,
        compressed_alarms: dict[str, Any],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> CaseRetrievalOutput:
        """Convenience method to retrieve cases from compressed alarm data.

        Args:
            compressed_alarms: Compressed alarm dictionary
            top_k: Number of results
            filters: Optional filters

        Returns:
            CaseRetrievalOutput
        """
        # Convert compressed alarms to text
        from app.services.embedding import create_case_text

        text = create_case_text(compressed_alarms)

        return self.invoke(
            CaseRetrievalInput(
                compressed_alarm_text=text,
                top_k=top_k,
                filters=filters,
            )
        )


# Global instance
case_retrieval_skill = CaseRetrievalSkill()
