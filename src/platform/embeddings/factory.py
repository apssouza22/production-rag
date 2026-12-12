from pathlib import Path

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.embeddings import Embeddings

from src.config import Settings, get_settings
from src.platform.embeddings.client import LangChainEmbeddingsClient
from src.platform.embeddings.exceptions import EmbeddingsProviderError
from src.platform.embeddings.protocol import EmbeddingsClient
from src.platform.embeddings.providers.jina import JinaEmbeddingsClientAdapter
from src.platform.embeddings.providers.openai import make_openai_embeddings

_SUPPORTED_PROVIDERS = frozenset({"openai", "jina"})


def _maybe_cache(embedder: Embeddings, settings: Settings) -> Embeddings:
    emb = settings.embeddings
    if not emb.cache_enabled:
        return embedder

    cache_path = Path(emb.cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    store = LocalFileStore(str(cache_path))
    return CacheBackedEmbeddings.from_bytes_store(
        embedder,
        store,
        namespace=emb.model,
        query_embedding_cache=True,
    )


def make_embeddings_client(settings: Settings | None = None) -> EmbeddingsClient:
    """Create the configured embeddings client (OpenAI by default)."""
    resolved = settings or get_settings()
    provider = resolved.embeddings.provider
    if provider not in _SUPPORTED_PROVIDERS:
        supported = ", ".join(sorted(_SUPPORTED_PROVIDERS))
        raise EmbeddingsProviderError(
            provider,
            f"Unsupported embeddings provider {provider!r}. Supported: {supported}.",
        )

    if provider == "jina":
        from src.domain.jinaai.jina_client import JinaEmbeddingsClient

        if not resolved.jina_api_key:
            raise EmbeddingsProviderError(provider, "JINA_API_KEY is required when EMBEDDINGS__PROVIDER=jina.")
        return JinaEmbeddingsClientAdapter(JinaEmbeddingsClient(api_key=resolved.jina_api_key))

    underlying = make_openai_embeddings(resolved)
    cached = _maybe_cache(underlying, resolved)
    return LangChainEmbeddingsClient(cached)


def make_embeddings_service(settings: Settings | None = None) -> EmbeddingsClient:
    """Alias for :func:`make_embeddings_client` (startup DI naming)."""
    return make_embeddings_client(settings)


__all__ = ["make_embeddings_client", "make_embeddings_service"]