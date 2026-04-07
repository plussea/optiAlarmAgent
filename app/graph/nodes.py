"""LangGraph node implementations for LATS workflow."""
import json
import uuid
from datetime import datetime
from typing import Any

import structlog
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.models.prompts import (
    ALARM_COMPRESSION_PROMPT,
    ROOT_CAUSE_AGGREGATION_PROMPT,
    ERROR_RECOVERY_PROMPT,
)
from app.models.schemas import (
    CausalChainInput,
    CaseRetrievalInput,
    CompressedAlarm,
    CompressedEvent,
)
from app.services.redis_cache import redis_cache
from app.skills.causal_chain import causal_chain_skill
from app.skills.case_retrieval import case_retrieval_skill

logger = structlog.get_logger()


def compress_alarms(state: dict[str, Any]) -> dict[str, Any]:
    """Compress raw alarms by temporal and topological aggregation.

    Args:
        state: Current state with raw_alarms

    Returns:
        Updated state with compressed_alarms
    """
    logger.info("node_compress_alarms_start")

    raw_alarms = state.get("raw_alarms", {})
    alarms_list = raw_alarms.get("alarms", [])

    if not alarms_list:
        logger.warning("no_alarms_to_compress")
        return {
            "compressed_alarms": {
                "summary_text": "No alarms provided",
                "time_window": {"start": "", "end": ""},
                "events": [],
                "total_devices_affected": 0,
            }
        }

    try:
        # Use LLM for intelligent compression
        llm = ChatOpenAI(
            model=settings.openai_model,
            temperature=0.0,
            api_key=settings.openai_api_key,
        )

        prompt = ALARM_COMPRESSION_PROMPT.format(
            raw_alarms_json=json.dumps(alarms_list, ensure_ascii=False, indent=2)
        )

        response = llm.invoke([HumanMessage(content=prompt)])

        # Parse JSON response
        content = response.content
        # Extract JSON from markdown code blocks if present
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        compressed_data = json.loads(content.strip())

        # Validate and structure the result
        compressed = CompressedAlarm(
            summary_text=compressed_data.get(
                "summary_text",
                f"Compressed {len(alarms_list)} alarms",
            ),
            time_window=compressed_data.get("time_window", {}),
            events=[
                CompressedEvent(**e) for e in compressed_data.get("compressed_events", [])
            ],
            total_devices_affected=compressed_data.get("total_devices_affected", 0),
        )

        logger.info(
            "node_compress_alarms_complete",
            event_count=len(compressed.events),
            device_count=compressed.total_devices_affected,
        )

        return {"compressed_alarms": compressed.model_dump()}

    except Exception as e:
        logger.error("alarm_compression_failed", error=str(e))
        # Fallback: simple compression without LLM
        return _simple_compress_alarms(alarms_list)


def _simple_compress_alarms(alarms_list: list[dict]) -> dict[str, Any]:
    """Simple rule-based compression as fallback.

    Args:
        alarms_list: List of raw alarm dictionaries

    Returns:
        Compressed alarm data
    """
    # Group by device
    by_device: dict[str, list[dict]] = {}
    for alarm in alarms_list:
        device_id = alarm.get("device_id", "unknown")
        by_device.setdefault(device_id, []).append(alarm)

    events = []
    for device_id, device_alarms in by_device.items():
        # Get primary alarm (highest severity)
        severity_order = {"Critical": 0, "Major": 1, "Minor": 2, "Warning": 3}
        sorted_alarms = sorted(
            device_alarms,
            key=lambda x: severity_order.get(x.get("severity", "Warning"), 4),
        )
        primary = sorted_alarms[0] if sorted_alarms else {}
        secondary = [a.get("alarm_code", "") for a in sorted_alarms[1:]]

        # Get timestamp range
        timestamps = [
            a.get("timestamp", "")
            for a in device_alarms
            if a.get("timestamp")
        ]
        timestamps.sort()

        events.append({
            "device_id": device_id,
            "primary_alarm": primary.get("alarm_code", "UNKNOWN"),
            "secondary_alarms": secondary,
            "timestamp_range": [timestamps[0], timestamps[-1]] if timestamps else ["", ""],
            "severity": primary.get("severity", "Warning"),
            "location_hint": primary.get("location"),
        })

    # Get overall time window
    all_timestamps = [
        a.get("timestamp", "")
        for a in alarms_list
        if a.get("timestamp")
    ]
    all_timestamps.sort()

    return {
        "compressed_alarms": {
            "summary_text": f"{len(alarms_list)} alarms from {len(by_device)} devices",
            "time_window": {
                "start": all_timestamps[0] if all_timestamps else "",
                "end": all_timestamps[-1] if all_timestamps else "",
            },
            "events": events,
            "total_devices_affected": len(by_device),
        }
    }


def select_candidates(state: dict[str, Any]) -> dict[str, Any]:
    """Select candidate nodes for root cause analysis.

    Args:
        state: Current state with compressed_alarms

    Returns:
        Updated state with candidate_nodes
    """
    logger.info("node_select_candidates_start")

    compressed = state.get("compressed_alarms", {})
    events = compressed.get("events", [])

    if not events:
        logger.warning("no_events_for_candidate_selection")
        return {"candidate_nodes": []}

    # Priority scoring
    severity_scores = {"Critical": 100, "Major": 50, "Minor": 20, "Warning": 10}

    candidates = []
    for event in events:
        device_id = event.get("device_id", "unknown")
        severity = event.get("severity", "Warning")
        primary_alarm = event.get("primary_alarm", "UNKNOWN")
        secondary = event.get("secondary_alarms", [])

        # Calculate priority score
        score = severity_scores.get(severity, 0)
        score += len(secondary) * 5  # Bonus for multiple alarms

        candidates.append({
            "id": device_id,
            "alarms": [primary_alarm] + secondary,
            "severity": severity,
            "score": score,
            "timestamp_range": event.get("timestamp_range", ["", ""]),
        })

    # Sort by score descending and limit
    candidates.sort(key=lambda x: x["score"], reverse=True)
    max_candidates = settings.max_candidate_nodes
    selected = candidates[:max_candidates]

    # Remove internal score field
    for c in selected:
        del c["score"]

    logger.info(
        "node_select_candidates_complete",
        candidate_count=len(selected),
        total_events=len(events),
    )

    return {"candidate_nodes": selected}


def causal_chain_node(state: dict[str, Any]) -> dict[str, Any]:
    """Execute causal chain analysis for a single candidate.

    This is called via Send() for each candidate node.

    Args:
        state: State containing candidate_node_id, alarm_codes, time_window

    Returns:
        Causal chain result to be merged into causal_chains
    """
    node_id = state.get("candidate_node_id")
    alarm_codes = state.get("alarm_codes", [])
    time_window = state.get("time_window", ("", ""))

    if not node_id:
        logger.error("causal_chain_node_missing_node_id")
        return {"causal_chains": []}

    logger.info("causal_chain_node_start", node_id=node_id)

    try:
        # Build input for the skill
        input_data = CausalChainInput(
            candidate_node_id=node_id,
            alarm_codes=alarm_codes,
            time_window=time_window if len(time_window) == 2 else ("", ""),
            max_depth=settings.causal_chain_max_depth,
        )

        # Invoke the skill
        result = causal_chain_skill.invoke(input_data)

        logger.info(
            "causal_chain_node_complete",
            node_id=node_id,
            path_depth=result.depth,
            temporal_score=result.temporal_consistency_score,
        )

        # Return as list for merging
        return {"causal_chains": [result.model_dump()]}

    except Exception as e:
        logger.error("causal_chain_node_failed", node_id=node_id, error=str(e))
        return {"causal_chains": []}


def case_retrieval_node(state: dict[str, Any]) -> dict[str, Any]:
    """Retrieve similar historical cases.

    Args:
        state: Current state with compressed_alarms

    Returns:
        Updated state with similar_cases
    """
    logger.info("case_retrieval_node_start")

    compressed = state.get("compressed_alarms", {})
    summary = compressed.get("summary_text", "")

    if not summary:
        logger.warning("no_summary_for_case_retrieval")
        return {"similar_cases": []}

    try:
        # Build input for the skill
        input_data = CaseRetrievalInput(
            compressed_alarm_text=summary,
            top_k=settings.vector_search_top_k,
            filters=state.get("filters"),
        )

        # Invoke the skill
        result = case_retrieval_skill.invoke(input_data)

        logger.info(
            "case_retrieval_node_complete",
            case_count=len(result.cases),
        )

        # Convert to plain dicts for state
        cases = [c.model_dump() for c in result.cases]
        return {"similar_cases": cases}

    except Exception as e:
        logger.error("case_retrieval_node_failed", error=str(e))
        return {"similar_cases": []}


def aggregate_results(state: dict[str, Any]) -> dict[str, Any]:
    """Aggregate results from causal chains and similar cases.

    Uses LLM to make final root cause determination.

    Args:
        state: Current state with causal_chains and similar_cases

    Returns:
        Final result with root_cause, reasoning, confidence, session_id
    """
    logger.info("node_aggregate_results_start")

    compressed = state.get("compressed_alarms", {})
    chains = state.get("causal_chains", [])
    cases = state.get("similar_cases", [])

    # Build branch details for prompt
    branch_details = []
    for i, chain in enumerate(chains):
        chain_id = chain.get("chain_id", f"chain_{i}")
        causal_path = chain.get("causal_path", [])
        root_candidates = chain.get("root_cause_candidates", [])

        branch_details.append({
            "branch_id": chain_id,
            "root_cause_candidates": root_candidates[:1] if root_candidates else [],
            "causal_path": [
                {
                    "node_id": node.get("node_id"),
                    "alarm_code": node.get("alarm_code"),
                    "timestamp": node.get("timestamp"),
                }
                for node in causal_path[:5]  # Limit path length in prompt
            ],
            "topology_valid": chain.get("topology_valid", False),
            "temporal_score": chain.get("temporal_consistency_score", 0.0),
            "depth": chain.get("depth", 0),
        })

    # Build similar cases for prompt
    similar_cases_text = []
    for case in cases[:5]:  # Limit cases in prompt
        similar_cases_text.append({
            "case_id": case.get("case_id"),
            "root_cause": case.get("root_cause"),
            "similarity": case.get("similarity"),
            "feedback_type": case.get("feedback_type"),
        })

    try:
        # Use LLM for aggregation
        llm = ChatOpenAI(
            model=settings.openai_model,
            temperature=0.0,
            api_key=settings.openai_api_key,
        )

        prompt = ROOT_CAUSE_AGGREGATION_PROMPT.format(
            compressed_alarm_summary=compressed.get("summary_text", ""),
            branch_details=json.dumps(branch_details, ensure_ascii=False, indent=2),
            similar_cases=json.dumps(similar_cases_text, ensure_ascii=False, indent=2),
        )

        response = llm.invoke([HumanMessage(content=prompt)])

        # Parse JSON response
        content = response.content
        # Extract JSON from markdown code blocks if present
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        result = json.loads(content.strip())

        # Extract root cause
        root_cause_data = result.get("root_cause", {})
        root_cause_id = root_cause_data.get("device_id", "unknown")
        confidence = root_cause_data.get("confidence", "low")
        reasoning = root_cause_data.get("reasoning_chain", "")

        # Generate session ID
        session_id = _generate_session_id()

        # Cache session context to Redis
        context = {
            "session_id": session_id,
            "compressed_alarms": compressed,
            "causal_chains": chains,
            "similar_cases": cases,
            "root_cause": root_cause_id,
            "confidence": confidence,
            "reasoning": reasoning,
            "involved_nodes": _extract_involved_nodes(chains),
        }
        redis_cache.set_session(session_id, context)

        logger.info(
            "node_aggregate_results_complete",
            session_id=session_id,
            root_cause=root_cause_id,
            confidence=confidence,
        )

        return {
            "root_cause": root_cause_id,
            "reasoning": reasoning,
            "confidence": confidence,
            "session_id": session_id,
            "alternative_cause": result.get("alternative_cause"),
            "recommended_actions": result.get("recommended_actions", []),
        }

    except Exception as e:
        logger.error("aggregate_results_failed", error=str(e))
        # Fallback: simple aggregation
        return _simple_aggregate(chains, cases, compressed)


def _simple_aggregate(
    chains: list[dict],
    cases: list[dict],
    compressed: dict,
) -> dict[str, Any]:
    """Simple aggregation as fallback when LLM fails.

    Args:
        chains: Causal chain results
        cases: Similar case results
        compressed: Compressed alarm data

    Returns:
        Aggregation result
    """
    # Find chain with highest temporal score
    best_chain = None
    best_score = -1
    for chain in chains:
        score = chain.get("temporal_consistency_score", 0)
        if score > best_score:
            best_score = score
            best_chain = chain

    # Determine confidence
    if best_score > 0.8:
        confidence = "high"
    elif best_score > 0.5:
        confidence = "medium"
    else:
        confidence = "low"

    # Extract root cause
    root_cause = "unknown"
    if best_chain:
        candidates = best_chain.get("root_cause_candidates", [])
        if candidates:
            root_cause = candidates[0]

    # Generate session ID
    session_id = _generate_session_id()

    # Cache context
    context = {
        "session_id": session_id,
        "compressed_alarms": compressed,
        "causal_chains": chains,
        "similar_cases": cases,
        "root_cause": root_cause,
        "confidence": confidence,
        "reasoning": f"Selected based on temporal score {best_score:.2f}",
        "involved_nodes": _extract_involved_nodes(chains),
    }
    redis_cache.set_session(session_id, context)

    return {
        "root_cause": root_cause,
        "reasoning": f"Fallback selection based on highest temporal score ({best_score:.2f})",
        "confidence": confidence,
        "session_id": session_id,
        "alternative_cause": None,
        "recommended_actions": ["Review alarm details manually"],
    }


def _generate_session_id() -> str:
    """Generate unique session ID."""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    unique = uuid.uuid4().hex[:8]
    return f"loc_{timestamp}_{unique}"


def _extract_involved_nodes(chains: list[dict]) -> list[str]:
    """Extract all unique node IDs from causal chains.

    Args:
        chains: List of causal chain results

    Returns:
        List of unique node IDs
    """
    nodes = set()
    for chain in chains:
        for node in chain.get("causal_path", []):
            if node_id := node.get("node_id"):
                nodes.add(node_id)
    return list(nodes)
