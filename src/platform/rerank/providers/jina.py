"""Jina reranker adapter."""

import logging

from src.domain.jinaai.jina_reranker_client import JinaRerankerClient

from ..instruction import apply_threshold_and_top_n, resolve_filter_cutoff
from ..schemas import RerankResult

logger = logging.getLogger(__name__)

_DEFAULT_JINA_RERANK_MODEL = "jina-reranker-v2-base-multilingual"


class JinaRerankerClientAdapter:
    """Adapts :class:`~src.domain.jinaai.jina_reranker_client.JinaRerankerClient` to :class:`RerankerClient`."""

    def __init__(
        self,
        client: JinaRerankerClient,
        *,
        default_model: str = "",
        configured_threshold: float | None = None,
    ) -> None:
        self._client = client
        self._default_model = default_model.strip() or _DEFAULT_JINA_RERANK_MODEL
        self._configured_threshold = configured_threshold

    @property
    def is_configured(self) -> bool:
        return self._client.is_configured

    def _resolve_model(self, model: str | None) -> str:
        if model and model.strip():
            return model.strip()
        return self._default_model

    async def _score_all(
        self,
        query: str,
        documents: list[str],
        model: str | None,
    ) -> list[tuple[int, float, str]]:
        if not documents:
            return []
        effective_model = self._resolve_model(model)
        top_n = len(documents)
        jina_results = await self._client.rerank(
            query=query,
            documents=documents,
            top_n=top_n,
            model=effective_model,
        )
        scored = [
            (result.index, float(result.relevance_score), documents[result.index])
            for result in jina_results
            if 0 <= result.index < len(documents)
        ]
        present = {idx for idx, _, _ in scored}
        for index, text in enumerate(documents):
            if index not in present:
                scored.append((index, 0.0, text))
        return scored

    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
        model: str | None = None,
        *,
        threshold: float | None = None,
    ) -> list[RerankResult]:
        if not documents or top_n == 0:
            return []
        effective_threshold = threshold if threshold is not None else self._configured_threshold
        effective_top_n = top_n if top_n is not None else len(documents)
        scored = await self._score_all(query, documents, model)
        filtered = apply_threshold_and_top_n(scored, threshold=effective_threshold, top_n=effective_top_n)
        return [RerankResult(index=idx, relevance_score=score, document=text) for idx, score, text in filtered]

    async def filter(
        self,
        query: str,
        documents: list[str],
        threshold: float | None = None,
        top_n: int | None = None,
        model: str | None = None,
    ) -> list[RerankResult]:
        if not documents or top_n == 0:
            return []
        cutoff = resolve_filter_cutoff(threshold, self._configured_threshold)
        scored = await self._score_all(query, documents, model)
        filtered = apply_threshold_and_top_n(scored, threshold=cutoff, top_n=top_n)
        return [RerankResult(index=idx, relevance_score=score, document=text) for idx, score, text in filtered]

    async def close(self) -> None:
        await self._client.close()