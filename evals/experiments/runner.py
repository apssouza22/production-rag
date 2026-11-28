"""Run the local-PDF experiment: ingest, generate queries, retrieve, and score with Ragas."""

import asyncio
import logging
from pathlib import Path
from typing import Any

from src.domain.db.factory import make_database
from src.domain.jinaai.factory import make_embeddings_service, make_reranker_client
from src.domain.kg.factory import make_dual_level_kg_retrieval_service
from src.domain.rrf.factory import make_hybrid_rrf_search
from src.domain.search.factory import make_rerank_search_service

from evals.core.evaluator import Evaluator
from evals.core.llm import make_eval_chat_model
from evals.core.metrics import Metric
from evals.core.ragas_metrics import build_experiment_metrics
from evals.core.report_publisher import ReportPublisher, make_file_report_publisher
from evals.core.reporting import (
    EvaluationReport,
    build_report,
    get_dataset_location,
    get_dataset_source_name,
)
from evals.core.runner import EvalRunner
from evals.experiments.config import ExperimentRunConfig, get_settings, materialize_experiment_app_settings
from evals.experiments.dataset import ExperimentDataset
from evals.experiments.ingestion import ensure_ingested
from evals.experiments.question_gen import QuestionGenerator
from evals.rag_evals.config import get_settings as get_rag_eval_settings

logger = logging.getLogger(__name__)

REPORTS_DIR = Path(__file__).parent.parent / "reports"


class ExperimentRunner(EvalRunner):
    """Wire ingestion, query generation, and retrieval into the shared evaluator."""

    def __init__(
        self,
        run_config: ExperimentRunConfig | None = None,
        metrics: list[Metric] | None = None,
        *,
        force_ingest: bool = False,
        regenerate_queries: bool = False,
        report_publisher: ReportPublisher | None = None,
    ) -> None:
        self.run_config = run_config or get_settings()
        self.settings = self.run_config.experiment
        self.app_settings = materialize_experiment_app_settings(self.run_config)
        self.force_ingest = force_ingest
        self.regenerate_queries = regenerate_queries

        if self.settings.retrieval_mode in ("kg", "pathrag") and not self.app_settings.kg.enabled:
            raise RuntimeError(
                "experiment retrieval_mode=kg or pathrag requires KG__ENABLED=true and a indexed KG "
                "for the experiment partition"
            )
        if self.settings.retrieval_mode == "pathrag" and not self.app_settings.kg.path_retrieval_enabled:
            raise RuntimeError(
                "experiment retrieval_mode=pathrag requires KG__PATH_RETRIEVAL_ENABLED=true"
            )

        self.chat_model = make_eval_chat_model(
            model=self.settings.evaluation_llm,
            api_key=self.settings.judge_api_key,
            base_url=self.settings.evaluation_base_url,
        )
        self.paper_rrf_search = make_hybrid_rrf_search(
            ingestion_name=self.settings.experiment_ingestion_name,
        )
        kg_retrieval_service = None
        if self.settings.retrieval_mode in ("kg", "pathrag"):
            kg_retrieval_service = make_dual_level_kg_retrieval_service(
                database=make_database(),
                settings=self.app_settings,
                reranker_client=make_reranker_client(),
            )
        self.rerank_search_service = make_rerank_search_service(
            paper_rrf_search=self.paper_rrf_search,
            embeddings_client=make_embeddings_service(),
            reranker_client=make_reranker_client(),
            config=self.run_config.query.to_rerank_config(),
            kg_retrieval_service=kg_retrieval_service,
        )
        self.question_generator = QuestionGenerator(
            paper_rrf_search=self.paper_rrf_search,
            chat_model=self.chat_model,
            settings=self.settings,
        )
        rag_eval_settings = get_rag_eval_settings().model_copy(
            update={"rag_eval_judge_backend": self.settings.experiment_judge_backend}
        )
        logger.info(
            "Experiment judge backend: %s (model=%s)",
            self.settings.experiment_judge_backend,
            self.settings.evaluation_llm,
        )
        self.metrics = (
            metrics if metrics is not None else build_experiment_metrics(self.chat_model, rag_eval_settings)
        )
        self.evaluator = Evaluator(self.metrics, progress_description="Evaluating experiment samples")
        self.report_publisher = report_publisher or make_file_report_publisher(reports_dir=REPORTS_DIR)
        self.report: EvaluationReport | None = None

    async def run_eval(self) -> dict[str, Any]:
        """Ingest if needed, build the dataset from retrieval, and score every sample."""
        logger.info(
            "Starting experiment evaluation (ingestion_name=%s, retrieval_mode=%s, top_k=%s)",
            self.settings.experiment_ingestion_name,
            self.settings.retrieval_mode,
            self.settings.experiment_top_k,
        )
        # The ingestion pipeline is synchronous and calls asyncio.run() internally.
        logger.info("Ingestion phase (force_ingest=%s)", self.force_ingest)
        ingestion = await asyncio.to_thread(
            ensure_ingested,
            self.paper_rrf_search,
            self.run_config,
            force=self.force_ingest,
        )
        logger.info(
            "Ingestion complete: skipped=%s chunk_count=%s",
            ingestion.get("skipped"),
            ingestion.get("chunk_count"),
        )
        queries = await self.question_generator.build_queries(regenerate=self.regenerate_queries)
        logger.info("Question set size: %s", len(queries))

        dataset = ExperimentDataset(
            queries=queries,
            rerank_search_service=self.rerank_search_service,
            chat_model=self.chat_model,
            settings=self.settings,
        )
        logger.info(
            "Scoring phase: %s metric(s) — %s",
            len(self.metrics),
            ", ".join(metric.name for metric in self.metrics),
        )
        response = await self.evaluator.evaluate(dataset)
        if not response.items:
            raise RuntimeError("No evaluation samples were built. Check that the experiment partition is indexed.")

        query_settings = self.run_config.query.model_dump(mode="json")
        self.report = build_report(
            response=response,
            run_type="experiment_evaluation",
            evaluation_model=self.settings.evaluation_llm,
            dataset_source=get_dataset_source_name(dataset),
            dataset_location=get_dataset_location(dataset),
            metadata={
                "settings_path": str(self.run_config.config_path),
                "ingestion": {
                    key: ingestion[key]
                    for key in ("skipped", "chunk_count", "ingestion_name", "kg")
                    if key in ingestion
                },
                "retrieval": {
                    "retrieval_mode": self.settings.retrieval_mode,
                    "top_k": self.settings.experiment_top_k,
                    "ingestion_name": self.settings.experiment_ingestion_name,
                    **query_settings,
                },
            },
        )

        self.report_publisher.publish(
            self.report,
            filename_prefix=f"evaluation_report_experiment_evaluation_{self.settings.retrieval_mode}",
        )

        duration = self.report.duration_seconds
        metric_summary = ", ".join(
            f"{name}={summary.average_score:.4f}"
            for name, summary in self.report.metrics_summary.items()
            if summary.success_count + summary.failure_count > 0
        )
        report_path = self.report.report_path
        logger.info(
            "Experiment evaluation finished in %.2fs | items %s/%s (success=%s failed=%s) | "
            "judge=%s | metrics: %s%s",
            duration,
            self.report.evaluated_items,
            self.report.total_items,
            self.report.successful_items,
            self.report.failed_items,
            self.settings.experiment_judge_backend,
            metric_summary or "none",
            f" | report: {report_path}" if report_path else "",
        )
        return self.report.model_dump(mode="json")
