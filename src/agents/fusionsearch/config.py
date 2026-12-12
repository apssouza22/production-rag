from typing import Any, Dict

from pydantic import BaseModel, Field

from src.config import ReasoningEffort, Settings, get_settings
from src.platform.graph.config import FaultToleranceConfig


class GraphConfig(BaseModel):
    """Configuration for the entire graph execution.

    This is the configuration used by AgenticRAGService for controlling
    graph behavior, retrieval settings, and execution parameters.

    :param max_retrieval_attempts: Maximum number of retrieval attempts before fallback
    :param guardrail_threshold: Threshold score for guardrail validation (0-100)
    :param model: Default model to use for LLM calls (e.g., "gpt-4o-mini")
    :param temperature: Temperature for LLM generation (0.0 = deterministic)
    :param top_k: Number of documents to retrieve from search
    :param use_hybrid: Whether to use hybrid search (BM25 + vector)
    :param enable_tracing: Whether to enable Langfuse tracing
    :param metadata: Additional runtime metadata for tracking and analytics
    :param settings: Application settings instance for environment and service config
    """

    max_retrieval_attempts: int = 2
    guardrail_threshold: int = 60
    retrieval_confidence_threshold: float = 0.35
    min_document_score: float = 0.25
    abstention_judge_threshold: float = 0.6
    enable_citation_validation: bool = True
    enable_abstention_judge: bool = True
    model: str = "gpt-5.6-luna"
    temperature: float = 0.0
    top_k: int = 3
    use_hybrid: bool = True
    enable_tracing: bool = True
    rerank_enabled: bool = True
    rerank_model: str = "jina-reranker-v2-base-multilingual"
    # OpenAI thinking / reasoning effort for gpt-5 / o-series models; None = use Settings.reasoning_effort
    reasoning_effort: ReasoningEffort | None = None
    metadata: Dict[str, Any] = {}
    fault_tolerance: FaultToleranceConfig = Field(default_factory=FaultToleranceConfig)
    settings: Settings = Field(default_factory=get_settings)
