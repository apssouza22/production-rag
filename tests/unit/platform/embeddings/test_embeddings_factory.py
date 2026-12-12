from unittest.mock import MagicMock, patch

import pytest
from src.config import EmbeddingsSettings, Settings
from src.platform.embeddings.exceptions import EmbeddingsProviderError
from src.platform.embeddings.factory import make_embeddings_client
from src.platform.embeddings.providers.jina import JinaEmbeddingsClientAdapter


def _settings(**embeddings_overrides: object) -> Settings:
    return Settings(
        embeddings=EmbeddingsSettings(**embeddings_overrides),  # type: ignore[arg-type]
    )


def test_make_embeddings_client_defaults_to_openai_wrapper():
    with patch(
        "src.platform.embeddings.factory.make_openai_embeddings",
        return_value=MagicMock(),
    ) as make_openai:
        with patch("src.platform.embeddings.factory._maybe_cache", side_effect=lambda e, _: e):
            client = make_embeddings_client(_settings())

    make_openai.assert_called_once()
    assert hasattr(client, "embed_query")


def test_make_embeddings_client_jina_provider():
    settings = _settings(provider="jina")
    settings = settings.model_copy(update={"jina_api_key": "test-key"})
    with patch("src.domain.jinaai.jina_client.JinaEmbeddingsClient") as jina_cls:
        jina_cls.return_value = MagicMock()
        client = make_embeddings_client(settings)

    assert isinstance(client, JinaEmbeddingsClientAdapter)


def test_make_embeddings_client_jina_requires_api_key():
    settings = _settings(provider="jina")
    settings = settings.model_copy(update={"jina_api_key": ""})
    with pytest.raises(EmbeddingsProviderError):
        make_embeddings_client(settings)