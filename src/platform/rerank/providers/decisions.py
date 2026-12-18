"""Decisions-model reranker using :mod:`src.platform.decisions`."""

import asyncio
import logging

from langchain_core.decisions import Noul

from src.platform.decisions.protocol import DecisionBackend

from ..exceptions import RerankProviderError
from ..instruction import (
    apply_threshold_and_top_n,
    resolve_filter_cutoff,
    validate_rerank_instruction,
)
from ..schemas import RerankResult
from ..settings_client import RerankerSettingsClient
from .decisions_batching import batch_document_items

logger = logging.getLogger(__name__)


def _resolve_rerank_decisions_model(settings_client: RerankerSettingsClient, model_override: str | None) -> str:
    explicit = (model_override or settings_client.model).strip() or None
    decisions = settings_client.decisions
    if explicit:
        return decisions.resolve_model(explicit)
    return decisions.resolve_model(decisions.agent_model)


class DecisionsRerankerClient:
    """Score each document with a binary Noul predicate against the query state."""

    def __init__(
        self,
        settings_client: RerankerSettingsClient,
        *,
        backend: DecisionBackend | None = None,
        instruction: str | None = None,
        model: str | None = None,
        configured_threshold: float | None = None,
    ) -> None:
        self._settings = settings_client
        self._decisions = settings_client.decisions
        self._instruction = validate_rerank_instruction(instruction or settings_client.instruction)
        self._configured_threshold = (
            configured_threshold if configured_threshold is not None else settings_client.threshold
        )
        self._model = _resolve_rerank_decisions_model(settings_client, model)
        self._backend = backend

    @property
    def is_configured(self) -> bool:
        if self._backend is not None:
            return True
        return self._decisions.is_configured

    def _require_backend(self) -> DecisionBackend:
        if not self.is_configured:
            raise RerankProviderError(
                self._settings.provider,
                "Decisions reranker is not configured (missing API credentials for the active decisions provider).",
            )
        if self._backend is None:
            self._backend = self._decisions.make_backend(self._model)
        return self._backend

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
        scored = await self._score(query, documents, model=model)
        filtered = apply_threshold_and_top_n(scored, threshold=effective_threshold, top_n=top_n)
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
        scored = await self._score(query, documents, model=model)
        filtered = apply_threshold_and_top_n(scored, threshold=cutoff, top_n=top_n)
        return [RerankResult(index=idx, relevance_score=score, document=text) for idx, score, text in filtered]

    def _resolve_backend(self, model: str | None) -> DecisionBackend:
        backend = self._require_backend()
        if model and model.strip():
            override = _resolve_rerank_decisions_model(self._settings, model)
            if override != self._model:
                return self._decisions.make_backend(override)
        return backend

    @staticmethod
    def _nouls_to_scored(
        batch: list[tuple[int, str]],
        response_nouls: dict[str, float],
        refusal_names: set[str],
    ) -> list[tuple[int, float, str]]:
        scored: list[tuple[int, float, str]] = []
        for index, text in batch:
            question_id = f"doc_{index}"
            if question_id in refusal_names or question_id not in response_nouls:
                score = 0.0
            else:
                score = float(response_nouls[question_id])
            scored.append((index, score, text))
        return scored

    async def _score_batch(
        self,
        backend: DecisionBackend,
        query: str,
        batch: list[tuple[int, str]],
        *,
        semaphore: asyncio.Semaphore,
    ) -> list[tuple[int, float, str]]:
        questions = {
            f"doc_{index}": Noul(instructions=self._instruction.format(document=text))
            for index, text in batch
        }
        async with semaphore:
            response = await backend.ainvoke(query, questions)
        return self._nouls_to_scored(batch, response.nouls, response.refusal_names())

    async def _score(
        self,
        query: str,
        documents: list[str],
        *,
        model: str | None = None,
    ) -> list[tuple[int, float, str]]:
        if not documents:
            return []

        backend = self._resolve_backend(model)
        indexed = list(enumerate(documents))
        batches = batch_document_items(indexed, self._settings.decisions_batch_size)
        semaphore = asyncio.Semaphore(self._settings.decisions_max_concurrency)

        batch_results = await asyncio.gather(
            *[self._score_batch(backend, query, batch, semaphore=semaphore) for batch in batches]
        )
        scored = [item for batch in batch_results for item in batch]
        scored.sort(key=lambda item: item[0])

        logger.debug(
            "Decisions rerank scored %d documents in %d batch invoke(s) (batch_size=%d, max_concurrency=%d)",
            len(scored),
            len(batches),
            self._settings.decisions_batch_size,
            self._settings.decisions_max_concurrency,
        )
        return scored

    async def close(self) -> None:
        return None