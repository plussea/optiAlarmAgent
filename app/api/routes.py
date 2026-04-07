"""FastAPI routes for fault location API."""
from typing import Any

from fastapi import APIRouter, HTTPException, status
import structlog

from app.config import settings
from app.graph.builder import get_agent
from app.models.schemas import (
    AlarmInput,
    CausalChainInput,
    CausalChainOutput,
    CaseRecycleInput,
    CaseRecycleOutput,
    CaseRetrievalInput,
    CaseRetrievalOutput,
    LocationResponse,
)
from app.skills.causal_chain import causal_chain_skill
from app.skills.case_recycle import case_recycle_skill
from app.skills.case_retrieval import case_retrieval_skill

logger = structlog.get_logger()
router = APIRouter()


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version,
    }


@router.post("/api/v1/faults/locate", response_model=LocationResponse)
async def locate_fault(request: AlarmInput) -> LocationResponse:
    """Execute LATS fault location workflow.

    This is the main endpoint for fault location. It:
    1. Compresses the input alarms
    2. Selects candidate nodes
    3. Parallelly executes causal chain analysis and case retrieval
    4. Aggregates results to determine root cause
    5. Stores session context in Redis for case recycling

    Args:
        request: AlarmInput with list of alarms

    Returns:
        LocationResponse with root cause and reasoning
    """
    logger.info(
        "locate_fault_request",
        alarm_count=len(request.alarms),
        region=request.region,
        device_type=request.device_type,
    )

    try:
        # Get the compiled agent
        agent = get_agent()

        # Prepare initial state
        initial_state = {
            "raw_alarms": request.model_dump(),
            "compressed_alarms": None,
            "candidate_nodes": [],
            "causal_chains": [],
            "similar_cases": [],
            "root_cause": "",
            "reasoning": "",
            "confidence": "low",
            "session_id": "",
            "filters": {
                "region": request.region,
                "device_type": request.device_type,
            },
        }

        # Execute the workflow
        result = await agent.ainvoke(initial_state)

        # Build response
        response = LocationResponse(
            root_cause={
                "device_id": result.get("root_cause", "unknown"),
                "alarm_code": _extract_primary_alarm(result),
            },
            confidence=result.get("confidence", "low"),
            reasoning=result.get("reasoning", ""),
            session_id=result.get("session_id", ""),
            causal_chains=result.get("causal_chains") if settings.debug else None,
            similar_cases=result.get("similar_cases") if settings.debug else None,
            alternative_cause=result.get("alternative_cause"),
            recommended_actions=result.get("recommended_actions", []),
        )

        logger.info(
            "locate_fault_complete",
            session_id=response.session_id,
            root_cause=response.root_cause,
            confidence=response.confidence,
        )

        return response

    except Exception as e:
        logger.error("locate_fault_failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Fault location failed: {str(e)}",
        )


@router.post("/api/v1/cases/recycle", response_model=CaseRecycleOutput)
async def recycle_case(request: CaseRecycleInput) -> CaseRecycleOutput:
    """Recycle a fault location case for learning.

    This endpoint is used to provide feedback on fault location results:
    - success: The predicted root cause was correct
    - false_negative: The predicted root cause was wrong (missed the actual root cause)
    - false_positive: The predicted root cause doesn't exist
    - partial: The prediction was partially correct

    Args:
        request: CaseRecycleInput with session_id or context and feedback

    Returns:
        CaseRecycleOutput with storage status
    """
    logger.info(
        "recycle_case_request",
        session_id=request.session_id,
        feedback_type=request.feedback_type,
    )

    try:
        result = case_recycle_skill.invoke(request)

        logger.info(
            "recycle_case_complete",
            status=result.status,
            case_id=result.case_id,
        )

        return result

    except Exception as e:
        logger.error("recycle_case_failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Case recycling failed: {str(e)}",
        )


@router.post("/api/v1/tools/causal_chain", response_model=CausalChainOutput)
async def tool_causal_chain(params: CausalChainInput) -> CausalChainOutput:
    """Direct access to CausalChainSkill.

    This endpoint allows external agents to use the causal chain
    traversal capability independently.

    Args:
        params: CausalChainInput parameters

    Returns:
        CausalChainOutput with traversal results
    """
    logger.info(
        "tool_causal_chain_request",
        node_id=params.candidate_node_id,
    )

    try:
        result = causal_chain_skill.invoke(params)
        return result

    except Exception as e:
        logger.error("tool_causal_chain_failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Causal chain analysis failed: {str(e)}",
        )


@router.post("/api/v1/tools/case_retrieval", response_model=CaseRetrievalOutput)
async def tool_case_retrieval(params: CaseRetrievalInput) -> CaseRetrievalOutput:
    """Direct access to CaseRetrievalSkill.

    This endpoint allows external agents to search for similar
    historical cases independently.

    Args:
        params: CaseRetrievalInput parameters

    Returns:
        CaseRetrievalOutput with similar cases
    """
    logger.info(
        "tool_case_retrieval_request",
        text_length=len(params.compressed_alarm_text),
    )

    try:
        result = case_retrieval_skill.invoke(params)
        return result

    except Exception as e:
        logger.error("tool_case_retrieval_failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Case retrieval failed: {str(e)}",
        )


@router.get("/api/v1/sessions/{session_id}")
async def get_session_status(session_id: str) -> dict[str, Any]:
    """Get the status of a fault location session.

    Args:
        session_id: Session identifier

    Returns:
        Session status and archived case ID if available
    """
    from app.services.redis_cache import redis_cache

    # Check if archived
    archived = redis_cache.is_archived(session_id)
    if archived:
        return {
            "session_id": session_id,
            "status": "archived",
            "case_id": archived,
        }

    # Check if active
    context = redis_cache.get_session(session_id)
    if context:
        return {
            "session_id": session_id,
            "status": "active",
            "root_cause": context.get("root_cause"),
            "confidence": context.get("confidence"),
            "created_at": context.get("timestamp"),
        }

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Session {session_id} not found",
    )


def _extract_primary_alarm(result: dict[str, Any]) -> str:
    """Extract primary alarm code from result.

    Args:
        result: Workflow result

    Returns:
        Primary alarm code
    """
    chains = result.get("causal_chains", [])
    for chain in chains:
        path = chain.get("causal_path", [])
        if path:
            return path[0].get("alarm_code", "UNKNOWN")
    return "UNKNOWN"
