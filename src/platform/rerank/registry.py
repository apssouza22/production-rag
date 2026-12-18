"""Provider registry for custom reranker implementations."""

from collections.abc import Callable

from .exceptions import RerankProviderError
from .protocol import RerankerClient
from .settings_client import RerankerSettingsClient

ProviderBuilder = Callable[[RerankerSettingsClient], RerankerClient]

_BUILDERS: dict[str, ProviderBuilder] = {}


def _normalize_name(name: str) -> str:
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("reranker provider name must be non-empty")
    return normalized


def register_reranker_provider(name: str, builder: ProviderBuilder, *, replace: bool = False) -> None:
    """Register a factory that builds a :class:`RerankerClient` for ``name``."""
    key = _normalize_name(name)
    if key in _BUILDERS and not replace:
        raise ValueError(f"reranker provider {name!r} is already registered")
    _BUILDERS[key] = builder


def unregister_reranker_provider(name: str) -> None:
    """Remove a registered provider builder."""
    _BUILDERS.pop(_normalize_name(name), None)


def list_reranker_providers() -> frozenset[str]:
    """Return names of registered custom providers (built-ins are not listed)."""
    return frozenset(_BUILDERS.keys())


def resolve_registered_builder(provider: str) -> ProviderBuilder | None:
    """Look up a custom builder by provider name (case-insensitive)."""
    key = provider.strip().lower()
    return _BUILDERS.get(key)


def require_registered_builder(provider: str) -> ProviderBuilder:
    """Return a custom builder or raise when the provider is unknown."""
    builder = resolve_registered_builder(provider)
    if builder is None:
        registered = ", ".join(sorted(_BUILDERS.keys())) or "(none)"
        raise RerankProviderError(
            provider,
            f"Unknown rerank provider {provider!r}. Registered custom providers: {registered}.",
        )
    return builder


def reset_reranker_providers_for_tests() -> None:
    """Clear custom registrations (unit tests only)."""
    _BUILDERS.clear()