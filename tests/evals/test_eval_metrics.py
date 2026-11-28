"""Tests for object-oriented metric implementations."""

from unittest.mock import AsyncMock, Mock, patch

import pytest
from evals.core.metrics import PromptMetric
from evals.core.ragas_metrics import (
    ContextPrecisionMetric,
    ContextRecallMetric,
    ContextRelevanceMetric,
    ContextUtilizationMetric,
    FactualCorrectnessMetric,
    FaithfulnessMetric,
    build_experiment_metrics,
    build_metrics,
)
from evals.core.schemas import EvalSample
from evals.live_req_evals.schemas import ScoreSchema
from evals.rag_evals.config import RagEvalSettings


@pytest.mark.asyncio
async def test_prompt_metric_scores_sample() -> None:
    judge = Mock()
    judge.ainvoke = AsyncMock(return_value=ScoreSchema(score=0.8, reasoning="Relevant response"))
    chat_model = Mock()
    chat_model.with_structured_output.return_value = judge
    metric = PromptMetric(
        name="relevancy",
        prompt="Judge relevance.",
        chat_model=chat_model,
    )

    result = await metric.score(EvalSample(input="question", output="answer"))

    assert result.name == "relevancy"
    assert result.value == 0.8
    assert result.reasoning == "Relevant response"


def test_build_ragas_metrics_returns_concrete_metric_objects() -> None:
    evaluator = Mock()
    ragas_settings = RagEvalSettings(rag_eval_judge_backend="ragas")
    with (
        patch("evals.core.ragas_metrics.RagasChatModel", return_value=Mock()),
        patch("evals.core.ragas_metrics.ContextRelevance", return_value=evaluator),
        patch("evals.core.ragas_metrics.ContextUtilization", return_value=evaluator),
        patch("evals.core.ragas_metrics.Faithfulness", return_value=evaluator),
        patch("evals.core.ragas_metrics.ContextPrecisionWithReference", return_value=evaluator),
        patch("evals.core.ragas_metrics.ContextRecall", return_value=evaluator),
        patch("evals.core.ragas_metrics.FactualCorrectness", return_value=evaluator),
    ):
        metrics = build_metrics(Mock(), ragas_settings)

    assert [type(metric) for metric in metrics] == [
        ContextRelevanceMetric,
        ContextUtilizationMetric,
        FaithfulnessMetric,
        ContextPrecisionMetric,
        ContextRecallMetric,
        FactualCorrectnessMetric,
    ]


def test_build_decisions_metrics_returns_concrete_metric_objects() -> None:
    decisions_settings = RagEvalSettings(rag_eval_judge_backend="decisions", evaluation_api_key="sk-test")
    metrics = build_metrics(Mock(), decisions_settings)

    assert [type(metric) for metric in metrics] == [
        ContextRelevanceMetric,
        ContextUtilizationMetric,
        FaithfulnessMetric,
        ContextPrecisionMetric,
        ContextRecallMetric,
        FactualCorrectnessMetric,
    ]
    assert all(metric._backend == "decisions" for metric in metrics)


def test_build_experiment_metrics_omits_faithfulness_and_factual_correctness() -> None:
    evaluator = Mock()
    ragas_settings = RagEvalSettings(rag_eval_judge_backend="ragas")
    with (
        patch("evals.core.ragas_metrics.RagasChatModel", return_value=Mock()),
        patch("evals.core.ragas_metrics.ContextRelevance", return_value=evaluator),
        patch("evals.core.ragas_metrics.ContextUtilization", return_value=evaluator),
        patch("evals.core.ragas_metrics.Faithfulness", return_value=evaluator),
        patch("evals.core.ragas_metrics.ContextPrecisionWithReference", return_value=evaluator),
        patch("evals.core.ragas_metrics.ContextRecall", return_value=evaluator),
        patch("evals.core.ragas_metrics.FactualCorrectness", return_value=evaluator),
    ):
        metrics = build_experiment_metrics(Mock(), ragas_settings)

    assert [metric.name for metric in metrics] == [
        "context_relevance",
        "context_utilization",
        "context_precision",
        "context_recall",
    ]