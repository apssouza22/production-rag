"""Multi-provider document reranking."""

from src.platform.rerank.exceptions import RerankError, RerankProviderError
from src.platform.rerank.factory import make_reranker_client, make_reranker_service, make_reranker_settings_client
from src.platform.rerank.instruction import DEFAULT_RERANK_INSTRUCTION
from src.platform.rerank.protocol import RerankerClient
from src.platform.rerank.registry import (
    list_reranker_providers,
    register_reranker_provider,
    unregister_reranker_provider,
)
from src.platform.rerank.schemas import RerankResult
from src.platform.rerank.settings_client import RerankerConfig, RerankerSettingsClient

__all__ = [
    "DEFAULT_RERANK_INSTRUCTION",
    "RerankError",
    "RerankProviderError",
    "RerankResult",
    "RerankerClient",
    "RerankerConfig",
    "RerankerSettingsClient",
    "list_reranker_providers",
    "make_reranker_client",
    "make_reranker_service",
    "make_reranker_settings_client",
    "register_reranker_provider",
    "unregister_reranker_provider",
]