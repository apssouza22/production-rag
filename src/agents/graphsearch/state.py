from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from src.agents.common.schemas import AnswerJudgement, CitationValidationResult
from src.agents.fusionsearch.models import GradingResult, GuardrailScoring, RoutingDecision, SourceItem
from src.domain.kg.schemas import KgEntityHit, KgPathHit, KgRelationHit


class AgentState(TypedDict):
    """State for the graphsearch agentic KG workflow."""

    messages: Annotated[list[AnyMessage], add_messages]
    original_query: Optional[str]
    rewritten_query: Optional[str]
    retrieval_attempts: int
    guardrail_result: Optional[GuardrailScoring]
    routing_decision: Optional[RoutingDecision]
    relevant_sources: List[SourceItem]
    grading_results: List[GradingResult]
    metadata: Dict[str, Any]
    retrieval_confidence: Optional[float]
    citation_validation: Optional[CitationValidationResult]
    answer_judgement: Optional[AnswerJudgement]
    abstained: bool
    abstention_reason: Optional[str]
    response_status: Optional[str]
    high_level_keywords: List[str]
    low_level_keywords: List[str]
    kg_entities: List[KgEntityHit]
    kg_relations: List[KgRelationHit]
    kg_paths: List[KgPathHit]
    evidence_chunk_count: int