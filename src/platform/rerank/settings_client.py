"""Reranker configuration facade decoupled from :class:`~src.config.Settings`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.config import Settings, get_settings
from src.platform.decisions.factory import make_decision_backend, resolve_decisions_model
from src.platform.decisions.protocol import DecisionBackend

DecisionsProvider = Literal["openai", "typesafe"]


@dataclass(frozen=True)
class RerankerConfig:
    """Immutable reranker options consumed by providers."""

    provider: str
    model: str
    instruction: str
    threshold: float | None
    jina_api_key: str


class RerankerSettingsClient:
    """Application-facing rerank configuration.

    Platform rerank code depends on this type instead of the root ``Settings`` model.
    Decisions-backend construction still uses the backing app settings internally.
    """

    def __init__(self, config: RerankerConfig, *, app_settings: Settings) -> None:
        self._config = config
        self._app_settings = app_settings

    @classmethod
    def from_app_settings(cls, app_settings: Settings) -> RerankerSettingsClient:
        """Snapshot rerank-relevant values from application settings."""
        rerank = app_settings.rerank
        config = RerankerConfig(
            provider=rerank.provider,
            model=rerank.model,
            instruction=rerank.instruction,
            threshold=rerank.threshold,
            jina_api_key=app_settings.jina_api_key,
        )
        return cls(config, app_settings=app_settings)

    @property
    def config(self) -> RerankerConfig:
        return self._config

    @property
    def provider(self) -> str:
        return self._config.provider

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def instruction(self) -> str:
        return self._config.instruction

    @property
    def threshold(self) -> float | None:
        return self._config.threshold

    @property
    def jina_api_key(self) -> str:
        return self._config.jina_api_key

    @property
    def decisions_provider(self) -> DecisionsProvider:
        return self._app_settings.decisions_provider

    @property
    def agent_model(self) -> str:
        return self._app_settings.agent_model

    @property
    def decisions_is_configured(self) -> bool:
        provider = self.decisions_provider
        if provider == "openai":
            return bool(self._app_settings.openai_api_key)
        if provider == "typesafe":
            return bool(self._app_settings.typesafe_api_key)
        return False

    def resolve_decisions_model(self, model_override: str | None = None) -> str:
        """Resolve the active decisions model for reranking."""
        explicit = (model_override or self.model).strip()
        resolved_override = explicit or None
        if resolved_override is not None:
            return resolve_decisions_model(self._app_settings, resolved_override)
        return resolve_decisions_model(self._app_settings, self.agent_model)

    def make_decision_backend(self, model: str | None = None) -> DecisionBackend:
        """Construct the configured decision backend for predicate reranking."""
        return make_decision_backend(self._app_settings, model)


def make_reranker_settings_client(app_settings: Settings | None = None) -> RerankerSettingsClient:
    """Create a rerank settings client from application settings."""
    return RerankerSettingsClient.from_app_settings(app_settings or get_settings())