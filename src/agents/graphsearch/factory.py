from typing import Optional

from src.config import get_settings
from src.domain.kg.dual_level_retrieval import DualLevelKGRetrievalService
from src.platform.langfuse.client import LangfuseTracer

from .config import GraphConfig
from .graph import GraphSearchGraph
from .service import GraphSearchService


def make_graph_search_graph(
    kg_retrieval_service: DualLevelKGRetrievalService,
    graph_config: GraphConfig,
    langfuse_tracer: Optional[LangfuseTracer] = None,
) -> GraphSearchGraph:
    return GraphSearchGraph(
        kg_retrieval_service=kg_retrieval_service,
        config=graph_config,
        langfuse_tracer=langfuse_tracer,
    )


def make_graph_search_service(
    kg_retrieval_service: DualLevelKGRetrievalService,
    langfuse_tracer: Optional[LangfuseTracer] = None,
    model: Optional[str] = None,
) -> GraphSearchService:
    settings = get_settings()
    graph_config = GraphConfig(model=model or settings.agent_model)
    graph_builder = make_graph_search_graph(
        kg_retrieval_service=kg_retrieval_service,
        graph_config=graph_config,
        langfuse_tracer=langfuse_tracer,
    )
    return GraphSearchService(
        graph_builder=graph_builder,
        langfuse_tracer=langfuse_tracer,
        graph_config=graph_config,
    )