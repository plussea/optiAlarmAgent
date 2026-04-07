"""Prompt templates for LLM interactions."""

# Alarm compression prompt
ALARM_COMPRESSION_PROMPT = """You are an optical network alarm preprocessing expert.
Analyze the following raw alarm list and compress it into a structured summary.

Raw Alarms:
{raw_alarms_json}

Compression Rules:
1. Group alarms by device proximity (same OLT port/OLT/region)
2. Merge alarms within 5-minute windows into single events
3. Identify the earliest alarm in each group as potential root cause indicator
4. Preserve Critical/Major alarms, compress Minor warnings if redundant

Output strictly in JSON format:
{{
    "compressed_events": [
        {
            "device_id": "string",
            "primary_alarm": "alarm_code",
            "secondary_alarms": ["list"],
            "timestamp_range": ["start", "end"],
            "severity": "Critical/Major/Minor",
            "location_hint": "brief topology location"
        }
    ],
    "time_window": {"start": "ISO8601", "end": "ISO8601"},
    "total_devices_affected": int
}}

Requirements:
- Only output JSON, no markdown code blocks
- Ensure temporal order is preserved
- Flag any temporal anomalies (future timestamps, out-of-sequence propagation)
"""

# Root cause aggregation prompt
ROOT_CAUSE_AGGREGATION_PROMPT = """You are a senior optical network diagnostician.
Determine the root cause based on graph traversal results and historical cases.

## Compressed Alarm Context
{compressed_alarm_summary}

## Candidate Paths (from Graph Traversal)
{branch_details}

Note for each branch:
- Topology Valid: Indicates if the causal path is physically reachable in network topology
- Temporal Score: 0.0-1.0 indicating if root cause timestamp precedes derived alarms
- Path Depth: Number of hops in causal chain

## Historical Similar Cases (from Vector Retrieval)
{similar_cases}

Decision Guidelines:
1. Priority 1: Branches with topology_valid=true AND temporal_score > 0.8
2. Priority 2: If historical cases match a candidate root cause, increase confidence
3. Priority 3: Prefer shorter causal chains (Occam's razor) unless historical evidence supports longer path
4. If multiple candidates have similar confidence, provide top 2 with investigation priority

Output Format:
```json
{
    "root_cause": {
        "device_id": "exact_device_id",
        "alarm_code": "specific_alarm",
        "confidence": "high/medium/low",
        "reasoning_chain": "step-by-step explanation citing branch_id or case_id",
        "investigation_priority": 1
    },
    "alternative_cause": {
        "device_id": "...",
        "confidence": "medium/low",
        "reasoning": "..."
    },
    "recommended_actions": [
        "Check optical power level at {device_id}",
        "Verify fiber connection between X and Y"
    ],
    "risk_factors": ["potential_false_positive_reasons"]
}
```

Critical Constraints:
- root_cause.device_id MUST be one of the candidates provided
- If temporal_score < 0.5 for all branches, set confidence to "low" and request manual review
- Never hallucinate device IDs not present in candidate list
"""

# Temporal validation prompt
TEMPORAL_VALIDATION_PROMPT = """Validate the temporal consistency of this causal chain:

Path: {causal_path_json}

Physics Check:
1. Calculate expected propagation delay based on fiber distance between consecutive nodes
2. Compare with actual timestamp differences
3. Flag if timestamp difference is negative (effect before cause) or physically impossible (>speed of light)

Return:
{{
    "is_valid": bool,
    "temporal_score": 0.0-1.0,
    "anomalies": ["description of temporal violations"],
    "physics_compliant": bool
}}
"""

# Alternative: Simple aggregation without LLM (for fallback)
SIMPLE_AGGREGATION_TEMPLATE = """Based on the analysis results:

Causal Chains: {chain_count} chains analyzed
Similar Cases: {case_count} historical cases found

Recommendation: Review the causal chain with highest temporal consistency score.
"""

# Error recovery prompt
ERROR_RECOVERY_PROMPT = """The previous aggregation failed to produce valid JSON.
Please re-evaluate and output ONLY valid JSON matching the required format.

Previous attempt errors: {error_details}

Data to analyze:
{data_summary}

Output valid JSON only, no explanatory text.
"""
