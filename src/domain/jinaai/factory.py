from typing import Optional

from src.config import Settings, get_settings

from .jina_reranker_client import JinaRerankerClient


def make_reranker_client(settings: Optional[Settings] = None) -> JinaRerankerClient:
    """Factory function to create Jina reranker client.

    :param settings: Optional settings instance
    :returns: JinaRerankerClient instance
    """
    if settings is None:
        settings = get_settings()

    return JinaRerankerClient(api_key=settings.jina_api_key)