import pytest
from src.platform.rerank.instruction import validate_rerank_instruction


def test_validate_instruction_rejects_missing_document_placeholder() -> None:
    with pytest.raises(ValueError, match="\\{document\\}"):
        validate_rerank_instruction("Relevant?")


def test_validate_instruction_rejects_unknown_placeholder() -> None:
    with pytest.raises(ValueError, match="unknown placeholder"):
        validate_rerank_instruction("Relevant to {query}: {document}")


def test_validate_instruction_accepts_document_placeholder() -> None:
    assert validate_rerank_instruction("Relevant? {document}") == "Relevant? {document}"