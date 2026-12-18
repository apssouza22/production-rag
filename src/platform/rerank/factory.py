"""Factory functions for rerank clients."""

from src.config import Settings

from .exceptions import RerankProviderError
from .protocol import RerankerClient
from .providers.decisions import DecisionsRerankerClient
from .providers.jina import JinaRerankerClientAdapter
from .registry import list_reranker_providers, resolve_registered_builder
from .settings_client import RerankerSettingsClient, make_reranker_settings_client

_BUILTIN_PROVIDERS = frozenset({"decisions", "jina"})


def _resolve_settings_client(
    settings_client: RerankerSettingsClient | None,
    app_settings: Settings | None,
) -> RerankerSettingsClient:
    if settings_client is not None:
        return settings_client
    if app_settings is not None:
        return RerankerSettingsClient.from_app_settings(app_settings)
    return make_reranker_settings_client()


def _build_decisions_client(settings_client: RerankerSettingsClient) -> RerankerClient:
    return DecisionsRerankerClient(settings_client)


def _build_jina_client(settings_client: RerankerSettingsClient) -> RerankerClient:
    if not settings_client.jina_api_key:
        raise RerankProviderError("jina", "JINA_API_KEY is required when RERANK__PROVIDER=jina.")
    from src.domain.jinaai.jina_reranker_client import JinaRerankerClient

    jina = JinaRerankerClient(api_key=settings_client.jina_api_key)
    return JinaRerankerClientAdapter(
        jina,
        default_model=settings_client.model,
        configured_threshold=settings_client.threshold,
    )


def make_reranker_client(
    app_settings: Settings | None = None,
    *,
    settings_client: RerankerSettingsClient | None = None,
    client: RerankerClient | None = None,
    provider: str | None = None,
) -> RerankerClient:
    """Create the configured rerank client or return a pre-built override."""
    if client is not None:
        return client

    resolved_client = _resolve_settings_client(settings_client, app_settings)
    selected = (provider or resolved_client.provider).strip().lower()
    if not selected:
        raise RerankProviderError("unknown", "Rerank provider name must be non-empty.")

    if selected == "decisions":
        return _build_decisions_client(resolved_client)
    if selected == "jina":
        return _build_jina_client(resolved_client)

    custom = resolve_registered_builder(selected)
    if custom is not None:
        return custom(resolved_client)

    supported = ", ".join(sorted(_BUILTIN_PROVIDERS | list_reranker_providers()))
    raise RerankProviderError(
        selected,
        f"Unsupported rerank provider {selected!r}. Supported: {supported}. "
        "Register custom providers with register_reranker_provider().",
    )


def make_reranker_service(
    app_settings: Settings | None = None,
    *,
    settings_client: RerankerSettingsClient | None = None,
    **kwargs: object,
) -> RerankerClient:
    """Alias for :func:`make_reranker_client` (startup DI naming)."""
    return make_reranker_client(app_settings, settings_client=settings_client, **kwargs)  # type: ignore[arg-type]


__all__ = ["make_reranker_client", "make_reranker_service", "make_reranker_settings_client"]