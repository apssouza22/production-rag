"""Contracts for embedding providers."""

from typing import Protocol


class EmbeddingsClient(Protocol):
    """Async facade for indexing and query embedding vectors."""

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""

    async def embed_passages(self, texts: list[str], batch_size: int = 100) -> list[list[float]]:
        """Embed document passages for indexing."""

    async def close(self) -> None:
        """Release provider resources, if any."""