from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.decisions import Noul
from src.config import RerankSettings, Settings
from src.platform.decisions.response import NormalizedDecisionResponse
from src.platform.rerank.exceptions import RerankProviderError
from src.platform.rerank.providers.decisions import DecisionsRerankerClient
from src.platform.rerank.settings_client import RerankerSettingsClient


def _settings_client(**rerank_overrides: object) -> RerankerSettingsClient:
    settings = Settings(
        openai_api_key="test-key",
        rerank=RerankSettings(**rerank_overrides),  # type: ignore[arg-type]
    )
    return RerankerSettingsClient.from_app_settings(settings)


@pytest.mark.asyncio
async def test_decisions_rerank_sorts_and_slices_top_n() -> None:
    backend = MagicMock()
    backend.ainvoke = AsyncMock(
        return_value=NormalizedDecisionResponse(
            model="gpt-test",
            nouls={"doc_0": 0.2, "doc_1": 0.9, "doc_2": 0.5},
        )
    )
    client = DecisionsRerankerClient(_settings_client(), backend=backend)
    results = await client.rerank("query", ["a", "b", "c"], top_n=2)

    backend.ainvoke.assert_awaited_once()
    state, questions = backend.ainvoke.await_args.args
    assert state == "query"
    assert set(questions.keys()) == {"doc_0", "doc_1", "doc_2"}
    assert all(isinstance(q, Noul) for q in questions.values())

    assert [r.index for r in results] == [1, 2]
    assert [r.relevance_score for r in results] == [0.9, 0.5]


@pytest.mark.asyncio
async def test_decisions_rerank_top_n_zero_skips_backend() -> None:
    backend = MagicMock()
    backend.ainvoke = AsyncMock()
    client = DecisionsRerankerClient(_settings_client(), backend=backend)
    assert await client.rerank("q", ["a"], top_n=0) == []
    backend.ainvoke.assert_not_awaited()


@pytest.mark.asyncio
async def test_decisions_filter_strict_threshold() -> None:
    backend = MagicMock()
    backend.ainvoke = AsyncMock(
        return_value=NormalizedDecisionResponse(
            model="gpt-test",
            nouls={"doc_0": 0.5, "doc_1": 0.51, "doc_2": 0.9},
        )
    )
    client = DecisionsRerankerClient(_settings_client(), backend=backend)
    results = await client.filter("query", ["a", "b", "c"], threshold=0.5)

    assert [r.index for r in results] == [2, 1]
    assert all(r.relevance_score > 0.5 for r in results)


@pytest.mark.asyncio
async def test_decisions_refusal_scores_zero() -> None:
    backend = MagicMock()
    backend.ainvoke = AsyncMock(
        return_value=NormalizedDecisionResponse(
            model="gpt-test",
            nouls={"doc_1": 0.8},
            refusals=frozenset({"doc_0"}),
        )
    )
    client = DecisionsRerankerClient(_settings_client(), backend=backend)
    results = await client.rerank("q", ["a", "b"])

    by_index = {r.index: r.relevance_score for r in results}
    assert by_index[0] == 0.0
    assert by_index[1] == 0.8


def test_decisions_unconfigured_is_false_without_credentials() -> None:
    client = DecisionsRerankerClient(
        RerankerSettingsClient.from_app_settings(Settings(openai_api_key="", rerank=RerankSettings()))
    )
    assert client.is_configured is False


@pytest.mark.asyncio
async def test_decisions_unconfigured_raises_on_rerank() -> None:
    client = DecisionsRerankerClient(
        RerankerSettingsClient.from_app_settings(Settings(openai_api_key="", rerank=RerankSettings()))
    )
    with pytest.raises(RerankProviderError):
        await client.rerank("q", ["doc"])


@pytest.mark.asyncio
async def test_decisions_rerank_splits_into_concurrent_batches() -> None:
    backend = MagicMock()

    async def fake_invoke(state: str, questions: dict[str, Noul]) -> NormalizedDecisionResponse:
        nouls = {name: 0.1 * (int(name.split("_")[1]) + 1) for name in questions}
        return NormalizedDecisionResponse(model="gpt-test", nouls=nouls)

    backend.ainvoke = AsyncMock(side_effect=fake_invoke)
    client = DecisionsRerankerClient(
        _settings_client(decisions_batch_size=2, decisions_max_concurrency=3),
        backend=backend,
    )
    docs = ["a", "b", "c", "d", "e"]
    results = await client.rerank("query", docs, top_n=5)

    assert backend.ainvoke.await_count == 3
    assert len(results) == 5
    assert [r.index for r in results] == [4, 3, 2, 1, 0]
    assert results[0].relevance_score == 0.5


@pytest.mark.asyncio
async def test_decisions_unconfigured_raises_on_filter() -> None:
    client = DecisionsRerankerClient(
        RerankerSettingsClient.from_app_settings(Settings(openai_api_key="", rerank=RerankSettings()))
    )
    with pytest.raises(RerankProviderError):
        await client.filter("q", ["doc"])