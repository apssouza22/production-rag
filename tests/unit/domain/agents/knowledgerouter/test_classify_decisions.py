from unittest.mock import AsyncMock, Mock, patch

import pytest
from src.agents.knowledgerouter.classify_decisions import classify_knowledge_sources
from src.agents.knowledgerouter.prompts import ROUTER_DATABASE_INSTRUCTIONS, ROUTER_DOCUMENTS_INSTRUCTIONS
from src.config import Settings
from src.platform.decisions.response import NormalizedDecisionResponse


def test_router_noul_instructions_are_interrogative_predicates() -> None:
    for instructions in (ROUTER_DOCUMENTS_INSTRUCTIONS, ROUTER_DATABASE_INSTRUCTIONS):
        assert instructions.startswith("Should ")
        assert instructions.endswith("?")


@pytest.mark.asyncio
async def test_classify_knowledge_sources_both_predicates():
    settings = Settings(openai_api_key="k", agent_model="gpt-6-luna")
    response = NormalizedDecisionResponse(
        model="gpt-test",
        nouls={"documents": 0.9, "database": 0.8},
    )
    backend = Mock()
    backend.ainvoke = AsyncMock(return_value=response)
    router_chat = Mock()

    with patch(
        "src.platform.decisions.client.make_decision_backend",
        return_value=backend,
    ):
        result = await classify_knowledge_sources(
            "How many BERT papers and what do they propose?",
            settings,
            "gpt-6-luna",
            router_chat_model=router_chat,
        )

    assert len(result) == 2
    assert {row["source"] for row in result} == {"documents", "database"}
    assert all(row["query"].startswith("How many BERT") for row in result)
