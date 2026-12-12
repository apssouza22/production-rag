import logging
from typing import Any

from langchain_core.tools import tool

from src.agents.graphsearch.confidence import (
    compute_kg_retrieval_confidence,
    filter_confident_chunks,
)
from src.agents.graphsearch.config import GraphConfig
from src.agents.graphsearch.utils import build_source_items_from_chunks
from src.domain.kg.context_format import format_kg_context
from src.domain.kg.dual_level_retrieval import DualLevelKGRetrievalService

logger = logging.getLogger(__name__)


def create_kg_retriever_tool(
    kg_retrieval_service: DualLevelKGRetrievalService,
    graph_config: GraphConfig,
):
    """Create a LangChain tool that wraps dual-level KG retrieval."""

    @tool
    async def retrieve_kg_context(
        query: str,
        top_k_entities: int | None = None,
        top_k_relations: int | None = None,
    ) -> dict[str, Any]:
        """Search the knowledge graph and return formatted context for answering research questions.

        :param query: Natural-language search query
        :param top_k_entities: Optional override for entity kNN width
        :param top_k_relations: Optional override for relation kNN width
        """
        entities_k = top_k_entities if top_k_entities is not None else graph_config.top_k_entities
        relations_k = top_k_relations if top_k_relations is not None else graph_config.top_k_relations

        logger.info("KG retrieval for query: %s...", query[:100])

        kg_result = await kg_retrieval_service.retrieve(
            query,
            top_k_entities=entities_k,
            top_k_relations=relations_k,
        )

        rerank_applied = len(kg_result.chunks) > 1 and any(chunk.rerank_score is not None for chunk in kg_result.chunks)
        confident_chunks = filter_confident_chunks(
            kg_result.chunks,
            min_document_score=graph_config.min_document_score,
            rerank_applied=rerank_applied,
        )
        retrieval_confidence = compute_kg_retrieval_confidence(confident_chunks, rerank_applied=rerank_applied)
        sources = build_source_items_from_chunks(confident_chunks, rerank_applied=rerank_applied)

        if len(confident_chunks) < len(kg_result.chunks):
            formatted_context = format_kg_context(
                kg_result.entities,
                kg_result.relations,
                confident_chunks,
                max_entity_tokens=graph_config.settings.kg.max_entity_tokens,
                max_relation_tokens=graph_config.settings.kg.max_relation_tokens,
                max_total_tokens=graph_config.settings.kg.max_total_tokens,
                paths=kg_result.paths,
                max_path_tokens=graph_config.settings.kg.max_path_tokens,
            )
        else:
            formatted_context = kg_result.formatted_context

        logger.info(
            "KG retrieval complete: entities=%d relations=%d paths=%d chunks=%d confident=%d confidence=%.3f",
            len(kg_result.entities),
            len(kg_result.relations),
            len(kg_result.paths),
            len(kg_result.chunks),
            len(confident_chunks),
            retrieval_confidence,
        )

        return {
            "formatted_context": formatted_context,
            "retrieval_confidence": retrieval_confidence,
            "document_count": len(confident_chunks),
            "rerank_applied": rerank_applied,
            "sources": [source.to_dict() for source in sources],
            "kg_metadata": {
                "high_level_keywords": kg_result.high_level_keywords,
                "low_level_keywords": kg_result.low_level_keywords,
                "entities": [entity.model_dump() for entity in kg_result.entities],
                "relations": [relation.model_dump() for relation in kg_result.relations],
                "paths": [path.model_dump() for path in kg_result.paths],
                "entities_count": len(kg_result.entities),
                "relations_count": len(kg_result.relations),
                "paths_count": len(kg_result.paths),
                "chunks_count": len(confident_chunks),
            },
        }

    return retrieve_kg_context