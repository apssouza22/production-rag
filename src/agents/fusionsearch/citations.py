"""Citation extraction and validation for generated answers."""

from __future__ import annotations

import re

from src.agents.fusionsearch.models import CitationValidationResult, SourceItem

SOURCE_CITATION_PATTERN = re.compile(r"\[Source:\s*([^\]]*)\]", re.IGNORECASE)
STRICT_ARXIV_ID_PATTERN = re.compile(
    r"^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?$",
    re.IGNORECASE,
)
ARXIV_VERSION_SUFFIX_PATTERN = re.compile(r"v\d+$", re.IGNORECASE)
INSUFFICIENT_INFO_MARKERS = (
    "don't have sufficient information",
    "do not have sufficient information",
    "don't have enough information",
    "do not have enough information",
)


def answer_indicates_insufficient_information(answer: str) -> bool:
    """Detect when the model appropriately declined to answer from context."""
    normalized = answer.lower()
    return any(marker in normalized for marker in INSUFFICIENT_INFO_MARKERS)


def normalize_arxiv_id(arxiv_id: str) -> str:
    """Normalize an arXiv ID for membership matching (lowercase, strip whitespace and trailing version)."""
    cleaned = arxiv_id.strip().lower()
    return ARXIV_VERSION_SUFFIX_PATTERN.sub("", cleaned)


def is_valid_arxiv_id(value: str) -> bool:
    """Return True when ``value`` is strictly a single modern or legacy arXiv ID."""
    return STRICT_ARXIV_ID_PATTERN.fullmatch(value.strip()) is not None


def extract_source_citations(answer: str) -> list[str]:
    """Extract raw citation payloads from ``[Source: <payload>]`` tags."""
    return [match.strip() for match in SOURCE_CITATION_PATTERN.findall(answer)]


def validate_citations(answer: str, sources: list[SourceItem]) -> CitationValidationResult:
    """Verify that every ``[Source: ...]`` citation is strictly a retrieved paper's arXiv ID."""
    source_citations = extract_source_citations(answer)
    source_arxiv_ids = {normalize_arxiv_id(source.arxiv_id) for source in sources if source.arxiv_id}

    valid_citations: list[str] = []
    invalid_citations: list[str] = []

    for citation in source_citations:
        if is_valid_arxiv_id(citation) and normalize_arxiv_id(citation) in source_arxiv_ids:
            valid_citations.append(citation)
        else:
            invalid_citations.append(citation)

    total_citations = len(source_citations)

    return CitationValidationResult(
        total_citations=total_citations,
        valid_citations=valid_citations,
        invalid_citations=invalid_citations,
        is_trustworthy=len(invalid_citations) == 0 and total_citations > 0,
    )
