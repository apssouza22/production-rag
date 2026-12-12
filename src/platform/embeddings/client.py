import logging

from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


class LangChainEmbeddingsClient:
    """Adapts a LangChain ``Embeddings`` instance to :class:`~src.platform.embeddings.protocol.EmbeddingsClient`."""

    def __init__(self, embedder: Embeddings) -> None:
        self._embedder = embedder
        logger.info("LangChain embeddings client initialized (%s)", type(embedder).__name__)

    async def embed_query(self, query: str) -> list[float]:
        return await self._embedder.aembed_query(query)

    async def embed_passages(self, texts: list[str], batch_size: int = 100) -> list[list[float]]:
        if not texts:
            return []

        embeddings: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            batch_embeddings = await self._embedder.aembed_documents(batch)
            embeddings.extend(batch_embeddings)
            logger.debug("Embedded batch of %s passages", len(batch))

        logger.info("Successfully embedded %s passages", len(texts))
        return embeddings

    async def close(self) -> None:
        return None