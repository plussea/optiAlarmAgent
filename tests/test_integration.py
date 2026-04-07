"""Integration tests for LATS workflow."""
import json
import pytest
from unittest.mock import MagicMock, patch, AsyncMock

from app.graph.builder import build_agent
from app.models.schemas import AlarmInput, AlarmItem, CaseRecycleInput


@pytest.fixture
def sample_alarms():
    """Create sample alarm data for testing."""
    return [
        {
            "device_id": "OLT-01",
            "alarm_code": "LOS",
            "timestamp": "2026-04-08T10:00:00",
            "severity": "Critical",
            "device_type": "OLT",
            "location": "Room A",
        },
        {
            "device_id": "ONU-01",
            "alarm_code": "LOS",
            "timestamp": "2026-04-08T10:00:15",
            "severity": "Major",
            "device_type": "ONU",
            "location": "Room B",
        },
        {
            "device_id": "ONU-02",
            "alarm_code": "LOW_OPTICAL",
            "timestamp": "2026-04-08T10:00:20",
            "severity": "Minor",
            "device_type": "ONU",
            "location": "Room C",
        },
    ]


@pytest.fixture
def mock_services():
    """Create mock services for integration testing."""
    mock_neo4j = MagicMock()
    mock_redis = MagicMock()
    mock_embedding = MagicMock()

    # Mock Neo4j responses
    mock_neo4j.get_causal_chain.return_value = [
        {
            "causal_path": [
                {
                    "node_id": "OLT-01",
                    "alarm_code": "LOS",
                    "timestamp": "2026-04-08T10:00:00",
                    "severity": "Critical",
                    "device_type": "OLT",
                },
                {
                    "node_id": "ONU-01",
                    "alarm_code": "LOS",
                    "timestamp": "2026-04-08T10:00:15",
                    "severity": "Major",
                    "device_type": "ONU",
                },
            ],
            "depth": 1,
        }
    ]
    mock_neo4j.vector_search_cases.return_value = [
        {
            "case_id": "CASE_001",
            "root_cause": "OLT-01",
            "similarity": 0.92,
            "feedback_type": "success",
        }
    ]

    # Mock Redis
    mock_redis.set_session.return_value = True
    mock_redis.get_session.return_value = {
        "compressed_alarms": {"summary_text": "Test"},
        "root_cause": "OLT-01",
        "involved_nodes": ["OLT-01", "ONU-01"],
    }
    mock_redis.archive_session.return_value = True

    # Mock embedding
    mock_embedding.embed_query.return_value = [0.1] * 1024
    mock_embedding.get_embedding_dimension.return_value = 1024

    return {
        "neo4j": mock_neo4j,
        "redis": mock_redis,
        "embedding": mock_embedding,
    }


@pytest.mark.asyncio
async def test_full_lats_workflow(sample_alarms, mock_services):
    """Test complete LATS workflow from alarms to root cause."""
    # Build the agent
    agent = build_agent()

    # Create initial state
    initial_state = {
        "raw_alarms": {"alarms": sample_alarms},
        "compressed_alarms": None,
        "candidate_nodes": [],
        "causal_chains": [],
        "similar_cases": [],
        "root_cause": "",
        "reasoning": "",
        "confidence": "low",
        "session_id": "",
        "filters": {},
    }

    # Patch services
    with patch("app.graph.nodes.causal_chain_skill.neo4j", mock_services["neo4j"]):
        with patch("app.graph.nodes.case_retrieval_skill.neo4j", mock_services["neo4j"]):
            with patch("app.graph.nodes.case_retrieval_skill.embedding", mock_services["embedding"]):
                with patch("app.graph.nodes.redis_cache", mock_services["redis"]):
                    # Mock LLM responses for compression and aggregation
                    mock_compress_response = MagicMock()
                    mock_compress_response.content = json.dumps({
                        "compressed_events": [
                            {
                                "device_id": "OLT-01",
                                "primary_alarm": "LOS",
                                "secondary_alarms": ["LOW_OPTICAL"],
                                "timestamp_range": ["2026-04-08T10:00:00", "2026-04-08T10:00:20"],
                                "severity": "Critical",
                                "location_hint": "OLT Room A",
                            }
                        ],
                        "time_window": {
                            "start": "2026-04-08T10:00:00",
                            "end": "2026-04-08T10:00:20",
                        },
                        "total_devices_affected": 3,
                    })

                    mock_aggregate_response = MagicMock()
                    mock_aggregate_response.content = json.dumps({
                        "root_cause": {
                            "device_id": "OLT-01",
                            "alarm_code": "LOS",
                            "confidence": "high",
                            "reasoning_chain": "Cascading LOS from OLT to ONUs",
                            "investigation_priority": 1,
                        },
                        "alternative_cause": None,
                        "recommended_actions": ["Check OLT-01 optical input"],
                    })

                    with patch("app.graph.nodes.ChatOpenAI") as mock_llm_class:
                        mock_llm = MagicMock()
                        mock_llm_class.return_value = mock_llm
                        mock_llm.invoke.side_effect = [
                            mock_compress_response,
                            mock_aggregate_response,
                        ]

                        # Execute workflow
                        result = await agent.ainvoke(initial_state)

                        # Verify results
                        assert result["root_cause"] == "OLT-01"
                        assert result["confidence"] == "high"
                        assert result["reasoning"] == "Cascading LOS from OLT to ONUs"
                        assert result["session_id"] != ""
                        assert len(result["causal_chains"]) > 0


@pytest.mark.asyncio
async def test_single_root_cause_scenario(mock_services):
    """Test single root cause scenario."""
    agent = build_agent()

    alarms = [
        {
            "device_id": "OLT-01",
            "alarm_code": "LOS",
            "timestamp": "2026-04-08T10:00:00",
            "severity": "Critical",
            "device_type": "OLT",
        }
    ]

    initial_state = {
        "raw_alarms": {"alarms": alarms},
        "compressed_alarms": None,
        "candidate_nodes": [],
        "causal_chains": [],
        "similar_cases": [],
        "root_cause": "",
        "reasoning": "",
        "confidence": "low",
        "session_id": "",
        "filters": {},
    }

    with patch("app.graph.nodes.causal_chain_skill.neo4j", mock_services["neo4j"]):
        with patch("app.graph.nodes.case_retrieval_skill.neo4j", mock_services["neo4j"]):
            with patch("app.graph.nodes.case_retrieval_skill.embedding", mock_services["embedding"]):
                with patch("app.graph.nodes.redis_cache", mock_services["redis"]):
                    mock_response = MagicMock()
                    mock_response.content = json.dumps({
                        "compressed_events": [{
                            "device_id": "OLT-01",
                            "primary_alarm": "LOS",
                            "severity": "Critical",
                        }],
                        "time_window": {"start": "2026-04-08T10:00:00", "end": "2026-04-08T10:00:00"},
                        "total_devices_affected": 1,
                    })

                    mock_agg_response = MagicMock()
                    mock_agg_response.content = json.dumps({
                        "root_cause": {
                            "device_id": "OLT-01",
                            "alarm_code": "LOS",
                            "confidence": "high",
                            "reasoning_chain": "Single OLT LOS alarm",
                        }
                    })

                    with patch("app.graph.nodes.ChatOpenAI") as mock_llm:
                        mock_llm.return_value.invoke.side_effect = [mock_response, mock_agg_response]

                        result = await agent.ainvoke(initial_state)
                        assert result["root_cause"] == "OLT-01"


@pytest.mark.asyncio
async def test_cascading_failure_scenario(mock_services):
    """Test cascading failure from OLT to multiple ONUs."""
    agent = build_agent()

    alarms = [
        {"device_id": "OLT-01", "alarm_code": "LOS", "timestamp": "2026-04-08T10:00:00", "severity": "Critical"},
        {"device_id": "ONU-01", "alarm_code": "LOS", "timestamp": "2026-04-08T10:00:10", "severity": "Major"},
        {"device_id": "ONU-02", "alarm_code": "LOS", "timestamp": "2026-04-08T10:00:15", "severity": "Major"},
        {"device_id": "ONU-03", "alarm_code": "LOW_OPTICAL", "timestamp": "2026-04-08T10:00:20", "severity": "Minor"},
    ]

    initial_state = {
        "raw_alarms": {"alarms": alarms},
        "compressed_alarms": None,
        "candidate_nodes": [],
        "causal_chains": [],
        "similar_cases": [],
        "root_cause": "",
        "reasoning": "",
        "confidence": "low",
        "session_id": "",
        "filters": {},
    }

    # Mock Neo4j to return cascading path
    mock_services["neo4j"].get_causal_chain.return_value = [
        {
            "causal_path": [
                {"node_id": "OLT-01", "alarm_code": "LOS", "timestamp": "2026-04-08T10:00:00"},
                {"node_id": "ONU-01", "alarm_code": "LOS", "timestamp": "2026-04-08T10:00:10"},
                {"node_id": "ONU-02", "alarm_code": "LOS", "timestamp": "2026-04-08T10:00:15"},
            ],
            "depth": 2,
        }
    ]

    with patch("app.graph.nodes.causal_chain_skill.neo4j", mock_services["neo4j"]):
        with patch("app.graph.nodes.case_retrieval_skill.neo4j", mock_services["neo4j"]):
            with patch("app.graph.nodes.case_retrieval_skill.embedding", mock_services["embedding"]):
                with patch("app.graph.nodes.redis_cache", mock_services["redis"]):
                    mock_response = MagicMock()
                    mock_response.content = json.dumps({
                        "compressed_events": [{
                            "device_id": "OLT-01",
                            "primary_alarm": "LOS",
                            "secondary_alarms": ["LOS", "LOS", "LOW_OPTICAL"],
                            "severity": "Critical",
                        }],
                        "time_window": {"start": "2026-04-08T10:00:00", "end": "2026-04-08T10:00:20"},
                        "total_devices_affected": 4,
                    })

                    mock_agg_response = MagicMock()
                    mock_agg_response.content = json.dumps({
                        "root_cause": {
                            "device_id": "OLT-01",
                            "alarm_code": "LOS",
                            "confidence": "high",
                            "reasoning_chain": "Cascading LOS from OLT affecting 3 ONUs",
                        }
                    })

                    with patch("app.graph.nodes.ChatOpenAI") as mock_llm:
                        mock_llm.return_value.invoke.side_effect = [mock_response, mock_agg_response]

                        result = await agent.ainvoke(initial_state)
                        assert result["root_cause"] == "OLT-01"
                        # Should penetrate to OLT level despite more ONU alarms


def test_alarm_input_validation():
    """Test alarm input validation."""
    # Valid input
    valid_input = AlarmInput(
        alarms=[
            AlarmItem(
                device_id="OLT-01",
                alarm_code="LOS",
                timestamp="2026-04-08T10:00:00",
                severity="Critical",
            )
        ]
    )
    assert len(valid_input.alarms) == 1
    assert valid_input.alarms[0].device_id == "OLT-01"


def test_case_recycle_input_validation():
    """Test case recycle input validation."""
    # Success feedback doesn't require actual_root_cause
    success_input = CaseRecycleInput(
        session_id="test_session",
        feedback_type="success",
    )
    assert success_input.actual_root_cause is None

    # False negative requires actual_root_cause
    with pytest.raises(ValueError):
        CaseRecycleInput(
            session_id="test_session",
            feedback_type="false_negative",
        )

    # False negative with actual_root_cause is valid
    valid_negative = CaseRecycleInput(
        session_id="test_session",
        feedback_type="false_negative",
        actual_root_cause="OLT-02",
    )
    assert valid_negative.actual_root_cause == "OLT-02"
