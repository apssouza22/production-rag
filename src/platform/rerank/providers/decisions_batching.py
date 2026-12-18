"""Batching helpers for concurrent Decisions rerank invokes."""

from __future__ import annotations


def batch_document_items(items: list[tuple[int, str]], batch_size: int) -> list[list[tuple[int, str]]]:
    """Split ``(index, text)`` pairs into fixed-size batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not items:
        return []
    batches: list[list[tuple[int, str]]] = []
    for offset in range(0, len(items), batch_size):
        batches.append(items[offset : offset + batch_size])
    return batches