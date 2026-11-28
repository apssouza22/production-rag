"""Pure scoring parity with Ragas v2."""

import math

import pytest
from evals.core.judge.scoring import (
    average_precision,
    context_recall_ratio,
    context_relevance_edge_score,
    dual_judge_relevance_score,
    factual_f1_score,
    faithfulness_ratio,
)


def test_average_precision_matches_ragas_formula() -> None:
    verdicts = [1, 0, 1, 1]
    expected_numerator = sum((sum(verdicts[: i + 1]) / (i + 1)) * verdicts[i] for i in range(len(verdicts)))
    expected = expected_numerator / (sum(verdicts) + 1e-10)
    assert average_precision(verdicts) == pytest.approx(expected)


def test_context_relevance_edge_cases() -> None:
    assert context_relevance_edge_score("", "context") == 0.0
    assert context_relevance_edge_score("same", "same") == 0.0
    assert context_relevance_edge_score("question with context embedded", "context") == 0.0
    assert context_relevance_edge_score("question", "distinct context") is None


def test_dual_judge_relevance_score() -> None:
    assert dual_judge_relevance_score(2, 2) == 1.0
    assert dual_judge_relevance_score(0, 2) == 0.5


def test_dual_judge_handles_nan() -> None:
    assert dual_judge_relevance_score(2, math.nan) == 1.0


def test_faithfulness_and_recall_ratios() -> None:
    assert faithfulness_ratio(2, 4) == 0.5
    assert math.isnan(faithfulness_ratio(0, 0))
    assert context_recall_ratio([1, 0, 1]) == pytest.approx(2 / 3)


def test_factual_f1_score() -> None:
    assert factual_f1_score(tp=2, fp=1, fn=1) == pytest.approx(0.67, abs=0.01)