import pytest

from src.config import Settings
from src.platform.decisions.exceptions import DecisionsProviderError
from src.platform.decisions.settings_client import DecisionsSettingsClient, make_decisions_settings_client


def test_is_configured_respects_provider() -> None:
    openai = DecisionsSettingsClient.from_app_settings(
        Settings(openai_api_key="sk", decisions_provider="openai")
    )
    typesafe = DecisionsSettingsClient.from_app_settings(
        Settings(typesafe_api_key="ts", decisions_provider="typesafe", openai_api_key="")
    )
    empty = DecisionsSettingsClient.from_app_settings(
        Settings(openai_api_key="", decisions_provider="openai")
    )

    assert openai.is_configured is True
    assert typesafe.is_configured is True
    assert empty.is_configured is False


def test_ensure_configured_raises_when_credentials_missing() -> None:
    client = DecisionsSettingsClient.from_app_settings(
        Settings(openai_api_key="", decisions_provider="openai")
    )
    with pytest.raises(DecisionsProviderError, match="not configured"):
        client.ensure_configured()


def test_make_backend_raises_when_unconfigured() -> None:
    client = DecisionsSettingsClient.from_app_settings(
        Settings(openai_api_key="", decisions_provider="openai")
    )
    with pytest.raises(DecisionsProviderError):
        client.make_backend()


def test_make_decisions_settings_client_uses_defaults() -> None:
    client = make_decisions_settings_client(Settings(openai_api_key="k"))
    assert client.provider == "openai"