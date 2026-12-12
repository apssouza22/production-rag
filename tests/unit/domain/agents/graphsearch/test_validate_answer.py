"""Tests for GraphSearchGraph validate_answer node."""

from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage
from src.agents.common.schemas import AnswerJudgement
from src.agents.fusionsearch.models import SourceItem
from src.agents.graphsearch.config import GraphConfig
from src.agents.graphsearch.graph import GraphSearchGraph
from src.agents.graphsearch.state import AgentState


@pytest.fixture
def graph_search_graph():
    kg_retrieval = Mock()
    config = GraphConfig(
        model="gpt-6-luna",
        temperature=0.0,
        max_retrieval_attempts=2,
        guardrail_threshold=60,
    )
    return GraphSearchGraph(kg_retrieval_service=kg_retrieval, config=config)


class TestGraphSearchValidateAnswerNode:
    @pytest.mark.asyncio
    async def test_validate_answer_abstains_on_invalid_citations(self, graph_search_graph, sample_human_message):
        sources = [
            SourceItem(
                arxiv_id="1706.03762",
                title="Attention Is All You Need",
                authors=["Vaswani"],
                url="https://arxiv.org/pdf/1706.03762.pdf",
                relevance_score=0.9,
            )
        ]
        state: AgentState = {
            "messages": [
                sample_human_message,
                AIMessage(content="Unsupported claim [Source: Unknown Paper]."),
            ],
            "relevant_sources": sources,
        }

        result = await graph_search_graph.validate_answer(state)

        assert result["abstained"] is True
        assert result["response_status"] == "abstained_citation"

    @pytest.mark.asyncio
    async def test_validate_answer_abstains_on_title_citation(self, graph_search_graph, sample_human_message):
        sources = [
            SourceItem(
                arxiv_id="1706.03762",
                title="Attention Is All You Need",
                authors=["Vaswani"],
                url="https://arxiv.org/pdf/1706.03762.pdf",
                relevance_score=0.9,
            )
        ]
        state: AgentState = {
            "messages": [
                sample_human_message,
                AIMessage(content="Transformers use attention [Source: Attention Is All You Need]."),
            ],
            "relevant_sources": sources,
        }

        result = await graph_search_graph.validate_answer(state)

        assert result["abstained"] is True
        assert result["response_status"] == "abstained_citation"
        assert result["citation_validation"].is_trustworthy is False

    @pytest.mark.asyncio
    async def test_validate_answer_passes_with_supported_judgement(self, graph_search_graph, sample_human_message):
        sources = [
            SourceItem(
                arxiv_id="1706.03762",
                title="Attention Is All You Need",
                authors=["Vaswani"],
                url="https://arxiv.org/pdf/1706.03762.pdf",
                relevance_score=0.9,
            )
        ]
        state: AgentState = {
            "messages": [
                sample_human_message,
                AIMessage(content="Transformers use attention [Source: 1706.03762]."),
            ],
            "relevant_sources": sources,
        }

        with patch(
            "src.agents.common.answer_validator.decide_answer_judgement",
            new=AsyncMock(
                return_value=AnswerJudgement(
                    verdict="supported",
                    confidence=0.92,
                    reasoning="Answer is grounded in the retrieved context",
                )
            ),
        ):
            result = await graph_search_graph.validate_answer(state)

        assert result["abstained"] is False
        assert result["response_status"] == "answered"
        assert result["citation_validation"].is_trustworthy is True
        assert result["citation_validation"].valid_citations == ["1706.03762"]

    @pytest.mark.asyncio
    async def test_validate_answer_bypasses_citation_check_on_insufficient_info(
        self, graph_search_graph, sample_human_message
    ):
        sources = [
            SourceItem(
                arxiv_id="1706.03762",
                title="Attention Is All You Need",
                authors=["Vaswani"],
                url="https://arxiv.org/pdf/1706.03762.pdf",
                relevance_score=0.9,
            )
        ]
        state: AgentState = {
            "messages": [
                sample_human_message,
                AIMessage(content="I don't have sufficient information to answer this question."),
            ],
            "relevant_sources": sources,
        }

        with patch(
            "src.agents.common.answer_validator.decide_answer_judgement",
            new=AsyncMock(
                return_value=AnswerJudgement(
                    verdict="supported",
                    confidence=0.9,
                    reasoning="Appropriate refusal when context is insufficient",
                )
            ),
        ):
            result = await graph_search_graph.validate_answer(state)

        assert result["response_status"] != "abstained_citation"
        assert "citation_validation" not in result