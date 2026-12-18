import pytest
from pydantic import ValidationError
from src.config import RerankSettings


def test_rerank_settings_defaults() -> None:
    settings = RerankSettings()
    assert settings.provider == "decisions"
    assert settings.model == ""
    assert settings.instruction == "Is this snippet relevant to answer the given query: {document}"
    assert settings.threshold is None
    assert settings.decisions_batch_size == 5
    assert settings.decisions_max_concurrency == 4


def test_rerank_settings_decisions_concurrency_bounds() -> None:
    with pytest.raises(ValidationError):
        RerankSettings(decisions_batch_size=0)
    with pytest.raises(ValidationError):
        RerankSettings(decisions_max_concurrency=0)


def test_rerank_settings_threshold_bounds() -> None:
    assert RerankSettings(threshold=0.0).threshold == 0.0
    assert RerankSettings(threshold=1.0).threshold == 1.0
    with pytest.raises(ValidationError):
        RerankSettings(threshold=-0.01)
    with pytest.raises(ValidationError):
        RerankSettings(threshold=1.01)