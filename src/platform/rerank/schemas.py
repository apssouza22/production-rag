"""Shared rerank result types."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RerankResult:
    """Single reranked document aligned with legacy Jina result shape."""

    index: int
    relevance_score: float
    document: str | None = None