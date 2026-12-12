"""Retrieval confidence for KG evidence chunks."""

from __future__ import annotations

from src.domain.kg.schemas import KgChunkHit

RERANK_SCORE_WEIGHT = 0.7
MEAN_TOP_K_WEIGHT = 0.3
TOP_K_FOR_MEAN = 3


def _chunk_relevance_score(chunk: KgChunkHit, *, index: int, rerank_applied: bool) -> float:
    if rerank_applied and chunk.rerank_score is not None:
        return max(0.0, min(1.0, chunk.rerank_score))
    return max(0.0, min(1.0, 1.0 / (1.0 + 0.1 * index)))


def normalize_chunk_scores(chunks: list[KgChunkHit], *, rerank_applied: bool) -> list[float]:
    if not chunks:
        return []
    return [_chunk_relevance_score(chunk, index=idx, rerank_applied=rerank_applied) for idx, chunk in enumerate(chunks)]


def compute_kg_retrieval_confidence(chunks: list[KgChunkHit], *, rerank_applied: bool) -> float:
    if not chunks:
        return 0.0
    scores = normalize_chunk_scores(chunks, rerank_applied=rerank_applied)
    top_score = scores[0]
    mean_top = sum(scores[:TOP_K_FOR_MEAN]) / min(len(scores), TOP_K_FOR_MEAN)
    return max(0.0, min(1.0, RERANK_SCORE_WEIGHT * top_score + MEAN_TOP_K_WEIGHT * mean_top))


def filter_confident_chunks(
    chunks: list[KgChunkHit],
    *,
    min_document_score: float,
    rerank_applied: bool,
) -> list[KgChunkHit]:
    if not chunks:
        return []
    scores = normalize_chunk_scores(chunks, rerank_applied=rerank_applied)
    return [chunk for chunk, score in zip(chunks, scores, strict=True) if score >= min_document_score]