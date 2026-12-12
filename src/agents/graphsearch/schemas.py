from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from src.agents.fusionsearch.schemas import AgenticAskResponse, SourceDetail
from src.domain.kg.schemas import KgEntityHit, KgPathHit, KgRelationHit


class GraphAskRequest(BaseModel):
    """Request for agentic KG graph search."""

    query: str = Field(..., description="User's question", min_length=1, max_length=1000)
    model: str = Field("gpt-4o-mini", description="LLM model for generation")
    top_k_entities: int | None = Field(None, description="Entity kNN width", ge=1, le=50)
    top_k_relations: int | None = Field(None, description="Relation kNN width", ge=1, le=50)


class GraphAskResponse(AgenticAskResponse):
    """Agentic KG search response with structured graph hits."""

    search_mode: Literal["kg", "pathrag"] = Field(..., description="KG retrieval mode label")
    high_level_keywords: List[str] = Field(default_factory=list)
    low_level_keywords: List[str] = Field(default_factory=list)
    entities: List[KgEntityHit] = Field(default_factory=list)
    relations: List[KgRelationHit] = Field(default_factory=list)
    paths: List[KgPathHit] = Field(default_factory=list)
    entities_count: int = 0
    relations_count: int = 0
    paths_count: int = 0
    guardrail_score: Optional[int] = Field(None, description="Guardrail score 0-100 when evaluated")