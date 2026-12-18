import pytest
from pydantic import ValidationError
from src.config import RerankSettings


def test_rerank_settings_defaults() -> None:
    settings = RerankSettings()
    assert settings.provider == "decisions"
    assert settings.model == ""
    assert settings.instruction == "Is this snippet relevant to answer the given query: {document}"
    assert settings.threshold is None


def test_rerank_settings_threshold_bounds() -> None:
    assert RerankSettings(threshold=0.0).threshold == 0.0
    assert RerankSettings(threshold=1.0).threshold == 1.0
    with pytest.raises(ValidationError):
        RerankSettings(threshold=-0.01)
    with pytest.raises(ValidationError):
        RerankSettings(threshold=1.01)