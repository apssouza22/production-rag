"""Message and KG source helpers for graphsearch."""

from __future__ import annotations

from src.agents.fusionsearch.models import SourceItem
from src.agents.fusionsearch.utils import (
    get_latest_context,
    get_latest_query,
    get_latest_retrieval_payload,
    parse_tool_message_content,
)
from src.agents.graphsearch.confidence import normalize_chunk_scores
from src.domain.kg.schemas import KgChunkHit

__all__ = [
    "get_latest_query",
    "get_latest_context",
    "get_latest_retrieval_payload",
    "parse_tool_message_content",
    "build_source_items_from_chunks",
]


def build_source_items_from_chunks(
    chunks: list[KgChunkHit],
    *,
    rerank_applied: bool,
) -> list[SourceItem]:
    if not chunks:
        return []

    scores = normalize_chunk_scores(chunks, rerank_applied=rerank_applied)
    best_by_arxiv: dict[str, tuple[SourceItem, int]] = {}

    for index, (chunk, relevance_score) in enumerate(zip(chunks, scores, strict=True)):
        arxiv_id = chunk.document_id
        if not arxiv_id:
            continue
        authors = [author.strip() for author in chunk.authors.split(",") if author.strip()] if chunk.authors else []
        item = SourceItem(
            arxiv_id=arxiv_id,
            title=chunk.title or arxiv_id,
            authors=authors,
            url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
            relevance_score=relevance_score,
        )
        existing = best_by_arxiv.get(arxiv_id)
        if existing is None or item.relevance_score > existing[0].relevance_score:
            best_by_arxiv[arxiv_id] = (item, index)

    ordered = sorted(best_by_arxiv.values(), key=lambda pair: pair[1])
    return [item for item, _ in ordered]