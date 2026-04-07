"""CaseRecycleSkill - Store fault location cases for learning."""
from datetime import datetime
from typing import Any

import structlog

from app.config import settings
from app.models.schemas import CaseRecycleInput, CaseRecycleOutput
from app.services.embedding import create_case_text, embedding_service
from app.services.neo4j_client import neo4j_manager
from app.services.redis_cache import redis_cache

logger = structlog.get_logger()


class CaseRecycleSkill:
    """Skill for recycling fault location cases into the knowledge graph.

    This skill stores positive and negative cases with embeddings,
    enabling continuous learning from feedback.
    """

    name = "case_recycle"
    description = "Recycle fault location case to knowledge graph for learning"

    def __init__(self, neo4j=None, redis=None, embedding=None):
        """Initialize the skill.

        Args:
            neo4j: Neo4j manager instance (defaults to global)
            redis: Redis cache instance (defaults to global)
            embedding: Embedding service instance (defaults to global)
        """
        self.neo4j = neo4j or neo4j_manager
        self.redis = redis or redis_cache
        self.embedding = embedding or embedding_service

    def invoke(self, input_data: CaseRecycleInput) -> CaseRecycleOutput:
        """Execute case recycling.

        Args:
            input_data: CaseRecycleInput with session/context and feedback

        Returns:
            CaseRecycleOutput with storage status
        """
        logger.info(
            "case_recycle_start",
            session_id=input_data.session_id,
            feedback_type=input_data.feedback_type,
        )

        # Resolve context
        context = self._resolve_context(input_data)
        if not context:
            return CaseRecycleOutput(
                status="failed",
                message="Could not resolve context from session_id or direct input",
                embedding_status=False,
            )

        try:
            # Generate case ID
            case_id = self._generate_case_id(
                input_data.session_id,
                input_data.feedback_type,
            )

            # Generate embedding
            case_text = create_case_text(
                context.get("compressed_alarms", {}),
                context.get("root_cause"),
            )
            embedding = self.embedding.embed_query(case_text)

            # Prepare case data
            case_data = {
                "case_id": case_id,
                "type": (
                    "positive" if input_data.feedback_type == "success" else "negative"
                ),
                "compressed": case_text,
                "root_cause": context.get("root_cause", ""),
                "actual_root_cause": input_data.actual_root_cause,
                "feedback_type": input_data.feedback_type,
                "notes": input_data.operator_notes,
                "tags": input_data.tags,
                "involved_nodes": context.get("involved_nodes", []),
            }

            # Store in Neo4j
            stored_id = self.neo4j.store_case(case_data, embedding)

            # Add relationships based on feedback type
            predicted_nodes = context.get("involved_nodes", [])
            self.neo4j.add_case_relationships(
                case_id=stored_id,
                feedback_type=input_data.feedback_type,
                predicted_nodes=predicted_nodes,
                actual_root=input_data.actual_root_cause,
            )

            # Archive session in Redis
            if input_data.session_id:
                self.redis.archive_session(input_data.session_id, stored_id)

            logger.info(
                "case_recycle_complete",
                case_id=stored_id,
                feedback_type=input_data.feedback_type,
            )

            return CaseRecycleOutput(
                status="stored",
                case_id=stored_id,
                message=f"Case stored as {input_data.feedback_type}",
                embedding_status=True,
            )

        except Exception as e:
            logger.error("case_recycle_failed", error=str(e))
            return CaseRecycleOutput(
                status="failed",
                message=f"Failed to store case: {str(e)}",
                embedding_status=False,
            )

    def _resolve_context(
        self,
        input_data: CaseRecycleInput,
    ) -> dict[str, Any] | None:
        """Resolve context from session_id or direct input.

        Args:
            input_data: Input with session_id or context

        Returns:
            Context dictionary or None
        """
        # Priority 1: Direct context
        if input_data.context:
            return input_data.context

        # Priority 2: Session from Redis
        if input_data.session_id:
            context = self.redis.get_session(input_data.session_id)
            if context:
                return context

            # Check if already archived
            archived = self.redis.is_archived(input_data.session_id)
            if archived:
                logger.warning(
                    "session_already_archived",
                    session_id=input_data.session_id,
                    case_id=archived,
                )
                return None

        return None

    def _generate_case_id(
        self,
        session_id: str | None,
        feedback_type: str,
    ) -> str:
        """Generate unique case ID.

        Args:
            session_id: Session identifier
            feedback_type: Type of feedback

        Returns:
            Unique case ID
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_part = session_id or "manual"
        return f"CASE_{timestamp}_{feedback_type}_{session_part[:20]}"

    def batch_recycle(
        self,
        cases: list[dict[str, Any]],
    ) -> list[CaseRecycleOutput]:
        """Recycle multiple cases in batch.

        Args:
            cases: List of case dictionaries

        Returns:
            List of results
        """
        results = []
        for case_data in cases:
            try:
                input_data = CaseRecycleInput(**case_data)
                result = self.invoke(input_data)
                results.append(result)
            except Exception as e:
                results.append(
                    CaseRecycleOutput(
                        status="failed",
                        message=f"Invalid input: {str(e)}",
                        embedding_status=False,
                    )
                )
        return results


# Global instance
case_recycle_skill = CaseRecycleSkill()
