"""Multi-provider decision-model integration."""

from src.platform.decisions.client import DecisionsClient
from src.platform.decisions.evaluator import DecisionEvaluator
from src.platform.decisions.exceptions import DecisionsProviderError
from src.platform.decisions.factory import make_decision_backend, make_openai_decisions, resolve_decisions_model
from src.platform.decisions.response import NormalizedDecisionResponse
from src.platform.decisions.settings_client import (
    DecisionsConfig,
    DecisionsSettingsClient,
    make_decisions_settings_client,
)

__all__ = [
    "DecisionsClient",
    "DecisionsConfig",
    "DecisionsProviderError",
    "DecisionsSettingsClient",
    "NormalizedDecisionResponse",
    "DecisionEvaluator",
    "make_decision_backend",
    "make_decisions_settings_client",
    "make_openai_decisions",
    "resolve_decisions_model",
]
