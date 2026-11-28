"""RAG retrieval metrics — Ragas or decision-backed judges."""

from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from ragas.metrics.collections import (
    ContextPrecisionWithReference,
    ContextRecall,
    ContextRelevance,
    ContextUtilization,
    FactualCorrectness,
    Faithfulness,
)

from evals.core.judge.engine import EvalJudgeEngine
from evals.core.judge.scorers import (
    score_context_precision,
    score_context_recall,
    score_context_relevance,
    score_factual_correctness,
    score_faithfulness,
)
from evals.core.llm import RagasChatModel
from evals.core.metrics import Metric, SampleField
from evals.core.schemas import EvalSample, MetricResult
from evals.core.eval_settings import EvalJudgeSettings, get_eval_judge_settings

JudgeBackend = Literal["decisions", "ragas"]

_EXPERIMENT_EXCLUDED_METRICS = frozenset({"faithfulness", "factual_correctness"})


class ContextRelevanceMetric(Metric):
    name = "context_relevance"
    description = "Checks whether retrieved chunks are relevant to the query (0–1, higher is better)."
    required_fields = frozenset({SampleField.INPUT, SampleField.CONTEXTS})

    def __init__(
        self,
        *,
        backend: JudgeBackend = "decisions",
        llm: Any | None = None,
        engine: EvalJudgeEngine | None = None,
    ) -> None:
        self._backend = backend
        self._evaluator = ContextRelevance(llm=llm) if backend == "ragas" else None
        self._engine = engine

    async def _score(self, sample: EvalSample) -> MetricResult:
        if self._backend == "ragas":
            assert self._evaluator is not None
            result = await self._evaluator.ascore(
                user_input=sample.input or "",
                retrieved_contexts=sample.contexts,
            )
            return MetricResult(name=self.name, value=float(result.value))
        assert self._engine is not None
        value = await score_context_relevance(self._engine, sample.input or "", sample.contexts)
        return MetricResult(name=self.name, value=float(value))


class ContextUtilizationMetric(Metric):
    name = "context_utilization"
    description = (
        "Measures retrieval ranking quality by checking if useful chunks appear before "
        "irrelevant ones, using the generated response instead of a reference answer."
    )
    required_fields = frozenset({SampleField.INPUT, SampleField.OUTPUT, SampleField.CONTEXTS})

    def __init__(
        self,
        *,
        backend: JudgeBackend = "decisions",
        llm: Any | None = None,
        engine: EvalJudgeEngine | None = None,
    ) -> None:
        self._backend = backend
        self._evaluator = ContextUtilization(llm=llm) if backend == "ragas" else None
        self._engine = engine

    async def _score(self, sample: EvalSample) -> MetricResult:
        if self._backend == "ragas":
            assert self._evaluator is not None
            result = await self._evaluator.ascore(
                user_input=sample.input or "",
                response=sample.output or "",
                retrieved_contexts=sample.contexts,
            )
            return MetricResult(name=self.name, value=float(result.value))
        assert self._engine is not None
        value = await score_context_precision(
            self._engine,
            sample.input or "",
            sample.output or "",
            sample.contexts,
        )
        return MetricResult(name=self.name, value=float(value))


class FaithfulnessMetric(Metric):
    name = "faithfulness"
    description = "Checks whether the response claims are supported by the retrieved contexts (0–1, higher is better)."
    required_fields = frozenset({SampleField.INPUT, SampleField.OUTPUT, SampleField.CONTEXTS})

    def __init__(
        self,
        *,
        backend: JudgeBackend = "decisions",
        llm: Any | None = None,
        engine: EvalJudgeEngine | None = None,
    ) -> None:
        self._backend = backend
        self._evaluator = Faithfulness(llm=llm) if backend == "ragas" else None
        self._engine = engine

    async def _score(self, sample: EvalSample) -> MetricResult:
        if self._backend == "ragas":
            assert self._evaluator is not None
            result = await self._evaluator.ascore(
                user_input=sample.input or "",
                response=sample.output or "",
                retrieved_contexts=sample.contexts,
            )
            return MetricResult(name=self.name, value=float(result.value))
        assert self._engine is not None
        value = await score_faithfulness(
            self._engine,
            sample.input or "",
            sample.output or "",
            sample.contexts,
        )
        return MetricResult(name=self.name, value=float(value))


class ContextPrecisionMetric(Metric):
    name = "context_precision"
    description = (
        "Measures whether relevant chunks are ranked above irrelevant ones, "
        "using the reference answer to judge chunk usefulness (0–1, higher is better)."
    )
    required_fields = frozenset({SampleField.INPUT, SampleField.REFERENCE, SampleField.CONTEXTS})

    def __init__(
        self,
        *,
        backend: JudgeBackend = "decisions",
        llm: Any | None = None,
        engine: EvalJudgeEngine | None = None,
    ) -> None:
        self._backend = backend
        self._evaluator = ContextPrecisionWithReference(llm=llm) if backend == "ragas" else None
        self._engine = engine

    async def _score(self, sample: EvalSample) -> MetricResult:
        if self._backend == "ragas":
            assert self._evaluator is not None
            result = await self._evaluator.ascore(
                user_input=sample.input or "",
                reference=sample.reference or "",
                retrieved_contexts=sample.contexts,
            )
            return MetricResult(name=self.name, value=float(result.value))
        assert self._engine is not None
        value = await score_context_precision(
            self._engine,
            sample.input or "",
            sample.reference or "",
            sample.contexts,
        )
        return MetricResult(name=self.name, value=float(value))


class ContextRecallMetric(Metric):
    name = "context_recall"
    description = "Measures how much of the reference answer can be attributed to the retrieved contexts (0–1, higher is better)."
    required_fields = frozenset({SampleField.INPUT, SampleField.REFERENCE, SampleField.CONTEXTS})

    def __init__(
        self,
        *,
        backend: JudgeBackend = "decisions",
        llm: Any | None = None,
        engine: EvalJudgeEngine | None = None,
    ) -> None:
        self._backend = backend
        self._evaluator = ContextRecall(llm=llm) if backend == "ragas" else None
        self._engine = engine

    async def _score(self, sample: EvalSample) -> MetricResult:
        if self._backend == "ragas":
            assert self._evaluator is not None
            result = await self._evaluator.ascore(
                user_input=sample.input or "",
                reference=sample.reference or "",
                retrieved_contexts=sample.contexts,
            )
            return MetricResult(name=self.name, value=float(result.value))
        assert self._engine is not None
        value = await score_context_recall(
            self._engine,
            sample.input or "",
            sample.reference or "",
            sample.contexts,
        )
        return MetricResult(name=self.name, value=float(value))


class FactualCorrectnessMetric(Metric):
    name = "factual_correctness"
    description = (
        "Compares claims in the generated response against the reference answer "
        "using claim-level verification (0–1, higher is better)."
    )
    required_fields = frozenset({SampleField.OUTPUT, SampleField.REFERENCE})

    def __init__(
        self,
        *,
        backend: JudgeBackend = "decisions",
        llm: Any | None = None,
        engine: EvalJudgeEngine | None = None,
    ) -> None:
        self._backend = backend
        self._evaluator = FactualCorrectness(llm=llm) if backend == "ragas" else None
        self._engine = engine

    async def _score(self, sample: EvalSample) -> MetricResult:
        if self._backend == "ragas":
            assert self._evaluator is not None
            result = await self._evaluator.ascore(
                response=sample.output or "",
                reference=sample.reference or "",
            )
            return MetricResult(name=self.name, value=float(result.value))
        assert self._engine is not None
        value = await score_factual_correctness(self._engine, sample.output or "", sample.reference or "")
        return MetricResult(name=self.name, value=float(value))


def _build_ragas_metrics(chat_model: BaseChatModel) -> list[Metric]:
    ragas_llm = RagasChatModel(chat_model)
    backend: JudgeBackend = "ragas"
    return [
        ContextRelevanceMetric(backend=backend, llm=ragas_llm),
        ContextUtilizationMetric(backend=backend, llm=ragas_llm),
        FaithfulnessMetric(backend=backend, llm=ragas_llm),
        ContextPrecisionMetric(backend=backend, llm=ragas_llm),
        ContextRecallMetric(backend=backend, llm=ragas_llm),
        FactualCorrectnessMetric(backend=backend, llm=ragas_llm),
    ]


def _build_decisions_metrics(settings: EvalJudgeSettings, chat_model: BaseChatModel) -> list[Metric]:
    engine = EvalJudgeEngine(settings, chat_model)
    backend: JudgeBackend = "decisions"
    return [
        ContextRelevanceMetric(backend=backend, engine=engine),
        ContextUtilizationMetric(backend=backend, engine=engine),
        FaithfulnessMetric(backend=backend, engine=engine),
        ContextPrecisionMetric(backend=backend, engine=engine),
        ContextRecallMetric(backend=backend, engine=engine),
        FactualCorrectnessMetric(backend=backend, engine=engine),
    ]


def build_metrics(
    chat_model: BaseChatModel,
    settings: EvalJudgeSettings | None = None,
) -> list[Metric]:
    """Create RAG eval metrics using the configured judge backend."""
    resolved = settings or get_eval_judge_settings()
    if resolved.judge_backend == "ragas":
        return _build_ragas_metrics(chat_model)
    return _build_decisions_metrics(resolved, chat_model)


def build_experiment_metrics(
    chat_model: BaseChatModel,
    settings: EvalJudgeSettings | None = None,
) -> list[Metric]:
    """Retrieval-focused metrics for local-PDF experiments."""
    return [metric for metric in build_metrics(chat_model, settings) if metric.name not in _EXPERIMENT_EXCLUDED_METRICS]