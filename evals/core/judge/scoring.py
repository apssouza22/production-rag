"""Pure scoring helpers matching Ragas v2 aggregation."""

import math


def average_precision(verdicts: list[int]) -> float:
    """Ragas context precision / utilization average precision."""
    if not verdicts:
        return float("nan")
    denominator = sum(verdicts) + 1e-10
    numerator = sum((sum(verdicts[: i + 1]) / (i + 1)) * verdicts[i] for i in range(len(verdicts)))
    return float(numerator / denominator)


def context_relevance_edge_score(user_input: str, context: str) -> float | None:
    """Return a score when Ragas short-circuits before judging, else None."""
    if not user_input.strip() or not context.strip():
        return 0.0
    if user_input.strip() == context.strip():
        return 0.0
    if context.strip() in user_input.strip():
        return 0.0
    return None


def dual_judge_relevance_score(rating1: int, rating2: int | float) -> float:
    """Average two 0–2 ratings on a 0–1 scale."""
    score1 = rating1 / 2.0
    score2 = rating2 / 2.0
    if not math.isnan(score1) and not math.isnan(score2):
        return (score1 + score2) / 2.0
    if not math.isnan(score1):
        return score1
    if not math.isnan(score2):
        return score2
    return float("nan")


def faithfulness_ratio(faithful: int, total: int) -> float:
    if total <= 0:
        return float("nan")
    return faithful / total


def context_recall_ratio(attributed: list[int]) -> float:
    if not attributed:
        return float("nan")
    return sum(attributed) / len(attributed)


def fbeta_score(tp: int, fp: int, fn: int, beta: float = 1.0) -> float:
    """Ragas factual_correctness F-beta."""
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    if precision == 0 and recall == 0:
        return 0.0
    beta_squared = beta**2
    return (1 + beta_squared) * (precision * recall) / ((beta_squared * precision) + recall)


def factual_f1_score(tp: int, fp: int, fn: int, *, beta: float = 1.0) -> float:
    return round(fbeta_score(tp, fp, fn, beta), 2)