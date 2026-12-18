from src.config import RerankSettings, Settings
from src.platform.decisions.settings_client import DecisionsSettingsClient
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
    assert isinstance(client.decisions, DecisionsSettingsClient)


def test_make_reranker_settings_client_uses_defaults() -> None:
    client = make_reranker_settings_client(Settings(openai_api_key="k"))
    assert client.provider == "decisions"