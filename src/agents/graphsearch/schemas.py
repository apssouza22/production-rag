from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from src.agents.fusionsearch.schemas import AskResponse, SourceDetail
from src.domain.kg.schemas import KgEntityHit, KgPathHit, KgRelationHit
from src.platform.tracing.schemas import GraphTrajectoryResponse


class GraphAskRequest(BaseModel):
    """Request for agentic KG graph search."""

    query: str = Field(..., description="User's question", min_length=1, max_length=1000)
    model: str = Field("gpt-6-luna", description="LLM model for generation")
    top_k_entities: int | None = Field(None, description="Entity kNN width", ge=1, le=50)
    top_k_relations: int | None = Field(None, description="Relation kNN width", ge=1, le=50)


class GraphAskResponse(AskResponse):
    """Agentic KG search response with structured graph hits."""

    search_mode: Literal["kg", "pathrag"] = Field(..., description="KG retrieval mode label")
    rewritten_query: Optional[str] = Field(
        None,
        description="LLM-rewritten search query when retrieval was retried with an expanded query",
    )
    reasoning_steps: List[str] = Field(..., description="Agent's decision-making steps")
    retrieval_attempts: int = Field(..., description="Number of KG retrieval attempts")
    retrieval_confidence: Optional[float] = Field(
        None,
        description="Aggregate retrieval confidence score between 0 and 1",
    )
    abstained: bool = Field(False, description="Whether the pipeline abstained from answering")
    abstention_reason: Optional[str] = Field(
        None,
        description="Machine-readable abstention reason when abstained is true",
    )
    response_status: str = Field(
        "answered",
        description="Pipeline outcome: answered or abstained_retrieval|citation|judge",
    )
    source_details: List[SourceDetail] = Field(
        default_factory=list,
        description="Structured source metadata with relevance scores",
    )
    trace_id: Optional[str] = Field(None, description="Langfuse trace ID for feedback and debugging")
    trajectory: Optional[GraphTrajectoryResponse] = Field(
        None,
        description="Full LangGraph execution trajectory captured during the request",
    )
    high_level_keywords: List[str] = Field(default_factory=list)
    low_level_keywords: List[str] = Field(default_factory=list)
    entities: List[KgEntityHit] = Field(default_factory=list)
    relations: List[KgRelationHit] = Field(default_factory=list)
    paths: List[KgPathHit] = Field(default_factory=list)
    entities_count: int = 0
    relations_count: int = 0
    paths_count: int = 0
    guardrail_score: Optional[int] = Field(None, description="Guardrail score 0-100 when evaluated")