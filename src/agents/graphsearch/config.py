from typing import Any, Dict

from pydantic import BaseModel, Field

from src.config import ReasoningEffort, Settings, get_settings
from src.platform.graph.config import FaultToleranceConfig


class GraphConfig(BaseModel):
    """Configuration for the graphsearch LangGraph agent."""

    max_retrieval_attempts: int = 2
    guardrail_threshold: int = 60
    retrieval_confidence_threshold: float = 0.35
    min_document_score: float = 0.25
    abstention_judge_threshold: float = 0.6
    enable_citation_validation: bool = True
    enable_abstention_judge: bool = True
    model: str = "gpt-5.6-luna"
    temperature: float = 0.0
    top_k_entities: int | None = None
    top_k_relations: int | None = None
    enable_tracing: bool = True
    reasoning_effort: ReasoningEffort | None = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    fault_tolerance: FaultToleranceConfig = Field(default_factory=FaultToleranceConfig)
    settings: Settings = Field(default_factory=get_settings)