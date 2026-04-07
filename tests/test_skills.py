"""Unit tests for core skills."""
import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from app.models.schemas import (
    CausalChainInput,
    CausalChainOutput,
    CaseRecycleInput,
    CaseRetrievalInput,
    CaseRetrievalOutput,
    RetrievedCase,
)
from app.skills.causal_chain import CausalChainSkill
from app.skills.case_recycle import CaseRecycleSkill
from app.skills.case_retrieval import CaseRetrievalSkill


class TestCausalChainSkill:
    """Tests for CausalChainSkill."""

    @pytest.fixture
    def mock_neo4j(self):
        """Create mock Neo4j manager."""
        mock = MagicMock()
        mock.get_causal_chain.return_value = [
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
                        "node_id": "ONU-05",
                        "alarm_code": "LOS",
                        "timestamp": "2026-04-08T10:00:15",
                        "severity": "Major",
                        "device_type": "ONU",
                    },
                ],
                "depth": 1,
            }
        ]
        return mock

    def test_causal_chain_success(self, mock_neo4j):
        """Test successful causal chain traversal."""
        skill = CausalChainSkill(neo4j=mock_neo4j)

        input_data = CausalChainInput(
            candidate_node_id="OLT-01",
            alarm_codes=["LOS"],
            time_window=("2026-04-08T09:00:00", "2026-04-08T11:00:00"),
            max_depth=3,
        )

        result = skill.invoke(input_data)

        assert isinstance(result, CausalChainOutput)
        assert result.chain_id == "chain_OLT-01"
        assert len(result.causal_path) == 2
        assert result.causal_path[0].node_id == "OLT-01"
        assert result.causal_path[1].node_id == "ONU-05"
        assert result.topology_valid is True
        assert result.temporal_consistency_score > 0.5
        assert "ONU-05" in result.root_cause_candidates

    def test_causal_chain_empty_result(self, mock_neo4j):
        """Test handling of empty causal chain."""
        mock_neo4j.get_causal_chain.return_value = []
        skill = CausalChainSkill(neo4j=mock_neo4j)

        input_data = CausalChainInput(
            candidate_node_id="UNKNOWN",
            alarm_codes=["LOS"],
            time_window=("2026-04-08T09:00:00", "2026-04-08T11:00:00"),
        )

        result = skill.invoke(input_data)

        assert result.causal_path == []
        assert result.root_cause_candidates == []
        assert result.depth == 0

    def test_causal_chain_error_handling(self, mock_neo4j):
        """Test error handling in causal chain skill."""
        mock_neo4j.get_causal_chain.side_effect = Exception("DB error")
        skill = CausalChainSkill(neo4j=mock_neo4j)

        input_data = CausalChainInput(
            candidate_node_id="OLT-01",
            alarm_codes=["LOS"],
            time_window=("2026-04-08T09:00:00", "2026-04-08T11:00:00"),
        )

        # Should not raise, returns empty result
        result = skill.invoke(input_data)

        assert result.causal_path == []
        assert result.topology_valid is False


class TestCaseRetrievalSkill:
    """Tests for CaseRetrievalSkill."""

    @pytest.fixture
    def mock_services(self):
        """Create mock services."""
        mock_neo4j = MagicMock()
        mock_embedding = MagicMock()
        mock_embedding.embed_query.return_value = [0.1] * 1024

        return {
            "neo4j": mock_neo4j,
            "embedding": mock_embedding,
        }

    def test_case_retrieval_success(self, mock_services):
        """Test successful case retrieval."""
        mock_services["neo4j"].vector_search_cases.return_value = [
            {
                "case_id": "CASE_001",
                "root_cause": "OLT-01",
                "actual_root_cause": "OLT-01",
                "description": "Fiber cut",
                "similarity": 0.92,
                "feedback_type": "success",
            },
            {
                "case_id": "CASE_002",
                "root_cause": "OLT-02",
                "similarity": 0.85,
                "feedback_type": "success",
            },
        ]

        skill = CaseRetrievalSkill(
            neo4j=mock_services["neo4j"],
            embedding=mock_services["embedding"],
        )

        input_data = CaseRetrievalInput(
            compressed_alarm_text="OLT-01 LOS affecting 5 ONUs",
            top_k=5,
        )

        result = skill.invoke(input_data)

        assert isinstance(result, CaseRetrievalOutput)
        assert len(result.cases) == 2
        assert result.cases[0].case_id == "CASE_001"
        assert result.cases[0].similarity == 0.92
        assert result.pattern_summary is not None
        assert len(result.confidence_distribution) == 2

    def test_case_retrieval_no_results(self, mock_services):
        """Test case retrieval with no matches."""
        mock_services["neo4j"].vector_search_cases.return_value = []

        skill = CaseRetrievalSkill(
            neo4j=mock_services["neo4j"],
            embedding=mock_services["embedding"],
        )

        input_data = CaseRetrievalInput(
            compressed_alarm_text="Unknown alarm pattern",
            top_k=5,
        )

        result = skill.invoke(input_data)

        assert result.cases == []
        assert result.pattern_summary is None

    def test_generate_pattern_summary(self, mock_services):
        """Test pattern summary generation."""
        skill = CaseRetrievalSkill(
            neo4j=mock_services["neo4j"],
            embedding=mock_services["embedding"],
        )

        cases = [
            RetrievedCase(
                case_id="1",
                root_cause="OLT-01",
                similarity=0.9,
                feedback_type="success",
            ),
            RetrievedCase(
                case_id="2",
                root_cause="OLT-01",
                similarity=0.85,
                feedback_type="success",
            ),
            RetrievedCase(
                case_id="3",
                root_cause="OLT-01",
                similarity=0.82,
                feedback_type="success",
            ),
        ]

        summary = skill._generate_pattern_summary(cases)

        assert "OLT-01" in summary
        assert "100%" in summary or "100" in summary


class TestCaseRecycleSkill:
    """Tests for CaseRecycleSkill."""

    @pytest.fixture
    def mock_services(self):
        """Create mock services."""
        mock_neo4j = MagicMock()
        mock_redis = MagicMock()
        mock_embedding = MagicMock()

        mock_neo4j.store_case.return_value = "CASE_TEST_001"
        mock_redis.get_session.return_value = {
            "compressed_alarms": {"summary_text": "Test alarm"},
            "root_cause": "OLT-01",
            "involved_nodes": ["OLT-01", "ONU-01"],
        }
        mock_embedding.embed_query.return_value = [0.1] * 1024

        return {
            "neo4j": mock_neo4j,
            "redis": mock_redis,
            "embedding": mock_embedding,
        }

    def test_recycle_success(self, mock_services):
        """Test successful case recycling."""
        skill = CaseRecycleSkill(
            neo4j=mock_services["neo4j"],
            redis=mock_services["redis"],
            embedding=mock_services["embedding"],
        )

        input_data = CaseRecycleInput(
            session_id="test_session_001",
            feedback_type="success",
            operator_notes="Prediction was correct",
        )

        result = skill.invoke(input_data)

        assert result.status == "stored"
        assert result.case_id is not None
        assert result.embedding_status is True
        mock_services["redis"].archive_session.assert_called_once()

    def test_recycle_false_negative(self, mock_services):
        """Test recycling with false negative feedback."""
        skill = CaseRecycleSkill(
            neo4j=mock_services["neo4j"],
            redis=mock_services["redis"],
            embedding=mock_services["embedding"],
        )

        input_data = CaseRecycleInput(
            session_id="test_session_001",
            feedback_type="false_negative",
            actual_root_cause="OLT-02",
            operator_notes="Missed the real root cause",
        )

        result = skill.invoke(input_data)

        assert result.status == "stored"
        mock_services["neo4j"].add_case_relationships.assert_called_once()

    def test_recycle_missing_context(self, mock_services):
        """Test recycling with missing context."""
        mock_services["redis"].get_session.return_value = None

        skill = CaseRecycleSkill(
            neo4j=mock_services["neo4j"],
            redis=mock_services["redis"],
            embedding=mock_services["embedding"],
        )

        input_data = CaseRecycleInput(
            session_id="nonexistent_session",
            feedback_type="success",
        )

        result = skill.invoke(input_data)

        assert result.status == "failed"
        assert "Could not resolve context" in result.message

    def test_recycle_with_direct_context(self, mock_services):
        """Test recycling with direct context instead of session."""
        skill = CaseRecycleSkill(
            neo4j=mock_services["neo4j"],
            redis=mock_services["redis"],
            embedding=mock_services["embedding"],
        )

        input_data = CaseRecycleInput(
            context={
                "compressed_alarms": {"summary_text": "Direct context test"},
                "root_cause": "OLT-03",
                "involved_nodes": ["OLT-03"],
            },
            feedback_type="partial",
            actual_root_cause="OLT-04",
            operator_notes="Partially correct",
        )

        result = skill.invoke(input_data)

        assert result.status == "stored"
        # Redis should not be called for context retrieval
        mock_services["redis"].get_session.assert_not_called()
