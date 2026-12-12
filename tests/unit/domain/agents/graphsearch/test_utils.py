"""Tests for graphsearch source building."""

from src.agents.graphsearch.utils import build_source_items_from_chunks
from src.domain.kg.schemas import KgChunkHit


def test_build_source_items_deduplicates_by_arxiv_id_keeps_highest_score():
    chunks = [
        KgChunkHit(
            chunk_key="1706.03762:0",
            document_id="1706.03762",
            chunk_index=0,
            chunk_text="a",
            title="Paper A",
            rerank_score=0.6,
        ),
        KgChunkHit(
            chunk_key="1706.03762:1",
            document_id="1706.03762",
            chunk_index=1,
            chunk_text="b",
            title="Paper A",
            rerank_score=0.9,
        ),
    ]
    sources = build_source_items_from_chunks(chunks, rerank_applied=True)
    assert len(sources) == 1
    assert sources[0].arxiv_id == "1706.03762"
    assert sources[0].relevance_score == 0.9
    assert sources[0].url == "https://arxiv.org/pdf/1706.03762.pdf"