from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from src import dependencies
from src.agents.graphsearch.service import GraphSearchService
from src.api import graph_ask
from src.config import get_settings
from src.dependencies import get_request_settings
from src.domain.kg.schemas import KgEntityHit


@pytest.fixture
def graph_ask_app() -> FastAPI:
    app = FastAPI()
    app.include_router(graph_ask.router)
    settings = get_settings()
    app.state.settings = settings
    app.state.graph_search_service = Mock(spec=GraphSearchService)
    app.dependency_overrides[get_request_settings] = lambda: app.state.settings
    return app


def test_ask_graph_disabled_returns_503(graph_ask_app: FastAPI) -> None:
    disabled_kg = graph_ask_app.state.settings.kg.model_copy(update={"enabled": False})
    graph_ask_app.state.settings = graph_ask_app.state.settings.model_copy(update={"kg": disabled_kg})

    with TestClient(graph_ask_app) as client:
        response = client.post("/api/v1/ask-graph", json={"query": "What is attention?"})

    assert response.status_code == 503


def test_ask_graph_success_returns_structured_kg_hits(graph_ask_app: FastAPI) -> None:
    enabled_kg = graph_ask_app.state.settings.kg.model_copy(update={"enabled": True})
    graph_ask_app.state.settings = graph_ask_app.state.settings.model_copy(update={"kg": enabled_kg})

    mock_service = graph_ask_app.state.graph_search_service
    mock_service.ask = AsyncMock(
        return_value={
            "query": "What is attention?",
            "answer": "Attention is a mechanism...",
            "sources": ["https://arxiv.org/pdf/1706.03762.pdf"],
            "source_details": [
                {
                    "arxiv_id": "1706.03762",
                    "title": "Attention",
                    "authors": ["Vaswani"],
                    "url": "https://arxiv.org/pdf/1706.03762.pdf",
                    "relevance_score": 0.9,
                }
            ],
            "chunks_used": 2,
            "search_mode": "kg",
            "high_level_keywords": ["architecture"],
            "low_level_keywords": ["attention"],
            "entities": [
                KgEntityHit(
                    entity_id="attention",
                    entity_name="Attention",
                    entity_type="METHOD",
                    description="desc",
                ).model_dump()
            ],
            "relations": [],
            "paths": [],
            "entities_count": 1,
            "relations_count": 0,
            "paths_count": 0,
            "reasoning_steps": ["Retrieved knowledge graph context (1 attempt(s))"],
            "retrieval_attempts": 1,
            "rewritten_query": None,
            "execution_time": 1.0,
            "guardrail_score": 90,
            "retrieval_confidence": 0.8,
            "answer_confidence": None,
            "citation_valid": None,
            "abstained": False,
            "abstention_reason": None,
            "response_status": "answered",
            "trace_id": None,
            "trajectory": None,
        }
    )

    graph_ask_app.dependency_overrides[dependencies.get_graph_search_service] = lambda: mock_service

    with TestClient(graph_ask_app) as client:
        response = client.post(
            "/api/v1/ask-graph",
            json={"query": "What is attention?", "top_k_entities": 5},
        )

    graph_ask_app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["search_mode"] == "kg"
    assert body["entities_count"] == 1
    assert body["entities"][0]["entity_id"] == "attention"
    assert body["chunks_used"] == 2
    mock_service.ask.assert_awaited_once()