import pytest
from src.platform.rerank.providers.decisions_batching import batch_document_items


def test_batch_document_items_splits_by_size() -> None:
    items = [(0, "a"), (1, "b"), (2, "c"), (3, "d")]
    assert batch_document_items(items, 2) == [[(0, "a"), (1, "b")], [(2, "c"), (3, "d")]]


def test_batch_document_items_single_batch_when_fits() -> None:
    items = [(0, "a"), (1, "b")]
    assert batch_document_items(items, 5) == [[(0, "a"), (1, "b")]]


def test_batch_document_items_rejects_invalid_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        batch_document_items([(0, "a")], 0)