from unittest.mock import MagicMock, patch

import pytest
from src.config import RerankSettings, Settings
from src.platform.rerank.exceptions import RerankProviderError
from src.platform.rerank.factory import make_reranker_client
from src.platform.rerank.providers.decisions import DecisionsRerankerClient
from src.platform.rerank.providers.jina import JinaRerankerClientAdapter
from src.platform.rerank.registry import register_reranker_provider, reset_reranker_providers_for_tests


def _settings(**overrides: object) -> Settings:
    base = {"openai_api_key": "k", "rerank": RerankSettings()}
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def setup_function() -> None:
    reset_reranker_providers_for_tests()


def teardown_function() -> None:
    reset_reranker_providers_for_tests()


def test_make_reranker_client_defaults_to_decisions() -> None:
    client = make_reranker_client(_settings())
    assert isinstance(client, DecisionsRerankerClient)


def test_make_reranker_client_jina_provider() -> None:
    settings = _settings(jina_api_key="jina-key", rerank=RerankSettings(provider="jina"))
    with patch("src.domain.jinaai.jina_reranker_client.JinaRerankerClient") as jina_cls:
        jina_cls.return_value = MagicMock(is_configured=True)
        client = make_reranker_client(settings)
    assert isinstance(client, JinaRerankerClientAdapter)


def test_make_reranker_client_jina_requires_api_key() -> None:
    settings = _settings(jina_api_key="", rerank=RerankSettings(provider="jina"))
    with pytest.raises(RerankProviderError) as exc:
        make_reranker_client(settings)
    assert exc.value.provider == "jina"


def test_register_custom_reranker_provider() -> None:
    sentinel = MagicMock()

    def build(_settings_client) -> MagicMock:
        return sentinel

    register_reranker_provider("custom", build)
    settings = _settings(rerank=RerankSettings(provider="custom"))
    assert make_reranker_client(settings) is sentinel

    with pytest.raises(ValueError, match="already registered"):
        register_reranker_provider("custom", build)

    register_reranker_provider("custom", build, replace=True)
    assert make_reranker_client(settings) is sentinel

    with pytest.raises(ValueError):
        register_reranker_provider("  ", build)


def test_make_reranker_client_client_override() -> None:
    custom = MagicMock()
    assert make_reranker_client(_settings(), client=custom) is custom