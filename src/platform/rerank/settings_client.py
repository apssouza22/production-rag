"""Reranker configuration facade decoupled from :class:`~src.config.Settings`."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import Settings, get_settings
from src.platform.decisions.settings_client import DecisionsSettingsClient


@dataclass(frozen=True)
class RerankerConfig:
    """Immutable reranker options consumed by providers."""

    provider: str
    model: str
    instruction: str
    threshold: float | None
    jina_api_key: str
    decisions_batch_size: int
    decisions_max_concurrency: int


class RerankerSettingsClient:
    """Application-facing rerank configuration.

    Platform rerank code depends on this type instead of the root ``Settings`` model.
    Decision backends are configured via :class:`~src.platform.decisions.settings_client.DecisionsSettingsClient`.
    """

    def __init__(
        self,
        config: RerankerConfig,
        *,
        decisions_settings: DecisionsSettingsClient,
    ) -> None:
        self._config = config
        self._decisions = decisions_settings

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
            decisions_batch_size=rerank.decisions_batch_size,
            decisions_max_concurrency=rerank.decisions_max_concurrency,
        )
        return cls(
            config,
            decisions_settings=DecisionsSettingsClient.from_app_settings(app_settings),
        )

    @property
    def config(self) -> RerankerConfig:
        return self._config

    @property
    def decisions(self) -> DecisionsSettingsClient:
        return self._decisions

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
    def decisions_batch_size(self) -> int:
        return self._config.decisions_batch_size

    @property
    def decisions_max_concurrency(self) -> int:
        return self._config.decisions_max_concurrency


def make_reranker_settings_client(app_settings: Settings | None = None) -> RerankerSettingsClient:
    """Create a rerank settings client from application settings."""
    resolved = app_settings or get_settings()
    return RerankerSettingsClient.from_app_settings(resolved)