from fastapi import APIRouter, HTTPException

from src.agents.fusionsearch.schemas import SourceDetail
from src.agents.graphsearch.schemas import GraphAskRequest, GraphAskResponse
from src.dependencies import GraphSearchDep, SettingsDep
from src.domain.kg.schemas import KgEntityHit, KgPathHit, KgRelationHit

router = APIRouter(prefix="/api/v1", tags=["graph-search"])


@router.post("/ask-graph", response_model=GraphAskResponse)
async def ask_graph(
    request: GraphAskRequest,
    graph_search: GraphSearchDep,
    settings: SettingsDep,
) -> GraphAskResponse:
    """Agentic knowledge-graph search with grading, rewrite, and abstention."""
    if not settings.kg.enabled:
        raise HTTPException(
            status_code=503,
            detail="Knowledge graph search is disabled. Set KG__ENABLED=true and index a corpus slice first.",
        )

    try:
        result = await graph_search.ask(
            query=request.query,
            model=request.model,
            top_k_entities=request.top_k_entities,
            top_k_relations=request.top_k_relations,
        )

        source_details = [
            SourceDetail(
                arxiv_id=item.get("arxiv_id", ""),
                title=item.get("title", ""),
                authors=item.get("authors", []),
                url=item.get("url", ""),
                relevance_score=float(item.get("relevance_score", 0.0)),
            )
            for item in result.get("source_details", [])
            if isinstance(item, dict)
        ]

        return GraphAskResponse(
            query=result["query"],
            answer=result["answer"],
            sources=result.get("sources", []),
            chunks_used=result.get("chunks_used", 0),
            search_mode=result["search_mode"],
            high_level_keywords=result.get("high_level_keywords", []),
            low_level_keywords=result.get("low_level_keywords", []),
            entities=[KgEntityHit.model_validate(item) for item in result.get("entities", [])],
            relations=[KgRelationHit.model_validate(item) for item in result.get("relations", [])],
            paths=[KgPathHit.model_validate(item) for item in result.get("paths", [])],
            entities_count=result.get("entities_count", 0),
            relations_count=result.get("relations_count", 0),
            paths_count=result.get("paths_count", 0),
            rewritten_query=result.get("rewritten_query"),
            reasoning_steps=result.get("reasoning_steps", []),
            retrieval_attempts=result.get("retrieval_attempts", 0),
            retrieval_confidence=result.get("retrieval_confidence"),
            answer_confidence=result.get("answer_confidence"),
            citation_valid=result.get("citation_valid"),
            abstained=result.get("abstained", False),
            abstention_reason=result.get("abstention_reason"),
            response_status=result.get("response_status", "answered"),
            source_details=source_details,
            trace_id=result.get("trace_id"),
            trajectory=result.get("trajectory"),
            guardrail_score=result.get("guardrail_score"),
        )

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}") from e