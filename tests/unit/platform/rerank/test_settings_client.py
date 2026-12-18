from src.config import RerankSettings, Settings
from src.platform.rerank.settings_client import RerankerSettingsClient, make_reranker_settings_client


def test_from_app_settings_snapshots_rerank_fields() -> None:
    app = Settings(
        jina_api_key="jina",
        rerank=RerankSettings(provider="jina", model="m1", threshold=0.42),
    )
    client = RerankerSettingsClient.from_app_settings(app)

    assert client.provider == "jina"
    assert client.model == "m1"
    assert client.threshold == 0.42
    assert client.jina_api_key == "jina"
    assert client.config.instruction == RerankSettings().instruction


def test_decisions_is_configured_respects_provider() -> None:
    openai = RerankerSettingsClient.from_app_settings(
        Settings(openai_api_key="sk", decisions_provider="openai")
    )
    typesafe = RerankerSettingsClient.from_app_settings(
        Settings(typesafe_api_key="ts", decisions_provider="typesafe", openai_api_key="")
    )
    empty = RerankerSettingsClient.from_app_settings(Settings(openai_api_key="", decisions_provider="openai"))

    assert openai.decisions_is_configured is True
    assert typesafe.decisions_is_configured is True
    assert empty.decisions_is_configured is False


def test_make_reranker_settings_client_uses_defaults() -> None:
    client = make_reranker_settings_client(Settings(openai_api_key="k"))
    assert client.provider == "decisions"