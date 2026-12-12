"""Tests for KG chunk retrieval confidence."""

from src.agents.graphsearch.confidence import (
    compute_kg_retrieval_confidence,
    filter_confident_chunks,
)
from src.domain.kg.schemas import KgChunkHit


def _chunk(*, document_id: str = "1706.03762", rerank_score: float | None = None, index: int = 0) -> KgChunkHit:
    return KgChunkHit(
        chunk_key=f"{document_id}:{index}",
        document_id=document_id,
        chunk_index=index,
        chunk_text="sample text",
        title="Sample",
        rerank_score=rerank_score,
    )


class TestKgChunkConfidence:
    def test_filter_rerank_scores_drops_below_threshold(self):
        chunks = [_chunk(rerank_score=0.9), _chunk(rerank_score=0.7, index=1), _chunk(rerank_score=0.1, index=2)]
        filtered = filter_confident_chunks(chunks, min_document_score=0.25, rerank_applied=True)
        assert len(filtered) == 2

    def test_compute_confidence_with_rerank_scores(self):
        chunks = [_chunk(rerank_score=0.9), _chunk(rerank_score=0.7, index=1)]
        confidence = compute_kg_retrieval_confidence(chunks, rerank_applied=True)
        expected = 0.7 * 0.9 + 0.3 * 0.8
        assert abs(confidence - expected) < 1e-6

    def test_unranked_single_chunk_gets_confidence_one(self):
        chunks = [_chunk(rerank_score=None)]
        confidence = compute_kg_retrieval_confidence(chunks, rerank_applied=False)
        assert confidence == 1.0

    def test_empty_chunks_zero_confidence(self):
        assert compute_kg_retrieval_confidence([], rerank_applied=False) == 0.0