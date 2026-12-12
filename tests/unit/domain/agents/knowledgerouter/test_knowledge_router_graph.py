"""Tests for KnowledgeRouterGraph parallel graph companion and synthesis filtering."""

from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.language_models import BaseChatModel
from src.agents.knowledgerouter.config import KnowledgeRouterConfig
from src.agents.knowledgerouter.graph import KnowledgeRouterGraph
from src.platform.graph import Send


@pytest.fixture
def router_graph() -> KnowledgeRouterGraph:
    mock_graph_search = Mock()
    mock_graph_search.ask = AsyncMock(
        return_value={
            "answer": "## Direct Answer\nGraph insight.",
            "sources": [],
            "search_mode": "kg",
            "entities_count": 1,
            "relations_count": 0,
            "paths_count": 0,
            "high_level_keywords": [],
            "low_level_keywords": ["attention"],
            "retrieval_attempts": 1,
            "reasoning_steps": [],
            "abstained": False,
            "response_status": "answered",
        }
    )
    return KnowledgeRouterGraph(
        router_model=Mock(spec=BaseChatModel),
        synthesis_model=Mock(spec=BaseChatModel),
        agentic_rag_service=Mock(),
        text_to_sql_service=Mock(),
        config=KnowledgeRouterConfig(model="gpt-4o-mini"),
        graph_search_service=mock_graph_search,
    )


@pytest.fixture
def router_graph_no_kg() -> KnowledgeRouterGraph:
    return KnowledgeRouterGraph(
        router_model=Mock(spec=BaseChatModel),
        synthesis_model=Mock(spec=BaseChatModel),
        agentic_rag_service=Mock(),
        text_to_sql_service=Mock(),
        config=KnowledgeRouterConfig(model="gpt-4o-mini"),
        graph_search_service=None,
    )


def test_route_to_agents_fans_out_graph_with_documents(router_graph: KnowledgeRouterGraph) -> None:
    state = {
        "query": "Explain transformers",
        "classifications": [{"source": "documents", "query": "Explain transformers"}],
        "results": [],
        "final_answer": "",
    }
    sends = router_graph.route_to_agents(state)
    assert len(sends) == 2
    targets = {send.node for send in sends}
    assert targets == {"documents", "graph"}


def test_route_to_agents_database_only_no_graph(router_graph: KnowledgeRouterGraph) -> None:
    state = {
        "query": "How many papers?",
        "classifications": [{"source": "database", "query": "How many papers?"}],
        "results": [],
        "final_answer": "",
    }
    sends = router_graph.route_to_agents(state)
    assert len(sends) == 1
    assert sends[0].node == "database"


def test_route_to_agents_no_graph_service(router_graph_no_kg: KnowledgeRouterGraph) -> None:
    state = {
        "query": "Explain transformers",
        "classifications": [{"source": "documents", "query": "Explain transformers"}],
        "results": [],
        "final_answer": "",
    }
    sends = router_graph_no_kg.route_to_agents(state)
    assert len(sends) == 1
    assert isinstance(sends[0], Send)
    assert sends[0].node == "documents"


def test_filter_results_drops_abstained_graph_when_documents_present() -> None:
    results = [
        {"source": "documents", "result": "Doc answer", "metadata": {}},
        {
            "source": "graph",
            "result": "I don't have enough information...",
            "metadata": {"abstained": True},
        },
    ]
    filtered = KnowledgeRouterGraph.filter_results_for_synthesis(results)
    assert len(filtered) == 1
    assert filtered[0]["source"] == "documents"


def test_filter_results_drops_failed_graph_companion() -> None:
    results = [
        {"source": "documents", "result": "Doc answer", "metadata": {}},
        {"source": "graph", "result": "", "metadata": {"failed": True}},
    ]
    filtered = KnowledgeRouterGraph.filter_results_for_synthesis(results)
    assert len(filtered) == 1
    assert filtered[0]["source"] == "documents"


@pytest.mark.asyncio
async def test_synthesize_returns_documents_only_when_graph_abstained(router_graph: KnowledgeRouterGraph) -> None:
    state = {
        "query": "What is attention?",
        "classifications": [],
        "results": [
            {"source": "documents", "result": "Attention maps queries to keys.", "metadata": {}},
            {"source": "graph", "result": "abstain msg", "metadata": {"abstained": True}},
        ],
        "final_answer": "",
    }
    out = await router_graph.synthesize_results(state)
    assert out["final_answer"] == "Attention maps queries to keys."


@pytest.mark.asyncio
async def test_query_graph_returns_structured_metadata(router_graph: KnowledgeRouterGraph) -> None:
    out = await router_graph.query_graph({"query": "What is attention?"})
    assert len(out["results"]) == 1
    item = out["results"][0]
    assert item["source"] == "graph"
    assert item["metadata"]["entities_count"] == 1
    assert item["metadata"]["abstained"] is False