"""Decisions configuration facade decoupled from :class:`~src.config.Settings`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.config import Settings, get_settings

from .exceptions import DecisionsProviderError
from .factory import make_decision_backend, resolve_decisions_model
from .protocol import DecisionBackend

DecisionsProvider = Literal["openai", "typesafe"]


@dataclass(frozen=True)
class DecisionsConfig:
    """Immutable decision-backend options."""

    provider: DecisionsProvider
    agent_model: str
    decisions_model: str


class DecisionsSettingsClient:
    """Application-facing decision model configuration and backend factory."""

    def __init__(self, config: DecisionsConfig, *, app_settings: Settings) -> None:
        self._config = config
        self._app_settings = app_settings

    @classmethod
    def from_app_settings(cls, app_settings: Settings) -> DecisionsSettingsClient:
        config = DecisionsConfig(
            provider=app_settings.decisions_provider,
            agent_model=app_settings.agent_model,
            decisions_model=app_settings.decisions_model,
        )
        return cls(config, app_settings=app_settings)

    @property
    def config(self) -> DecisionsConfig:
        return self._config

    @property
    def provider(self) -> DecisionsProvider:
        return self._config.provider

    @property
    def agent_model(self) -> str:
        return self._config.agent_model

    @property
    def decisions_model(self) -> str:
        return self._config.decisions_model

    @property
    def is_configured(self) -> bool:
        """Return whether credentials exist for the active decisions provider."""
        if self.provider == "openai":
            return bool(self._app_settings.openai_api_key)
        if self.provider == "typesafe":
            return bool(self._app_settings.typesafe_api_key)
        return False

    def ensure_configured(self) -> None:
        """Raise when the active provider cannot be invoked."""
        if self.is_configured:
            return
        raise DecisionsProviderError(
            self.provider,
            "Decision backend is not configured (missing API credentials for the active decisions provider).",
        )

    def resolve_model(self, model: str | None = None) -> str:
        """Resolve a decisions model name using application defaults."""
        return resolve_decisions_model(self._app_settings, model)

    def make_backend(self, model: str | None = None) -> DecisionBackend:
        """Construct the configured decision backend, validating credentials first."""
        self.ensure_configured()
        return make_decision_backend(self._app_settings, model)


def make_decisions_settings_client(app_settings: Settings | None = None) -> DecisionsSettingsClient:
    """Create a decisions settings client from application settings."""
    return DecisionsSettingsClient.from_app_settings(app_settings or get_settings())