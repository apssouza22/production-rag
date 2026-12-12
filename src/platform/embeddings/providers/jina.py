import logging

from src.domain.jinaai.jina_client import JinaEmbeddingsClient

logger = logging.getLogger(__name__)


class JinaEmbeddingsClientAdapter:
    """Adapts the legacy Jina HTTP client to :class:`~src.platform.embeddings.protocol.EmbeddingsClient`."""

    def __init__(self, client: JinaEmbeddingsClient) -> None:
        self._client = client
        logger.info("Jina embeddings adapter initialized")

    async def embed_query(self, query: str) -> list[float]:
        return await self._client.embed_query(query)

    async def embed_passages(self, texts: list[str], batch_size: int = 100) -> list[list[float]]:
        return await self._client.embed_passages(texts, batch_size=batch_size)

    async def close(self) -> None:
        await self._client.close()