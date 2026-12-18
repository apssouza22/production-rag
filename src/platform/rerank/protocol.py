"""Contracts for rerank providers."""

from typing import Protocol

from .schemas import RerankResult


class RerankerClient(Protocol):
    """Async facade for scoring and ordering candidate document texts."""

    @property
    def is_configured(self) -> bool:
        """Return whether this client can invoke its backend."""

    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
        model: str | None = None,
        *,
        threshold: float | None = None,
    ) -> list[RerankResult]:
        """Score documents against the query, sort descending, optionally filter and slice."""

    async def filter(
        self,
        query: str,
        documents: list[str],
        threshold: float | None = None,
        top_n: int | None = None,
        model: str | None = None,
    ) -> list[RerankResult]:
        """Keep documents with relevance_score strictly above cutoff, sorted descending."""

    async def close(self) -> None:
        """Release provider resources, if any."""