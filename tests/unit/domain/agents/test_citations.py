"""Tests for strict [Source: <arXiv ID>] citation validation, prompts, and context formatting."""

from src.agents.common.answer_validator import CitationVerifier
from src.agents.fusionsearch.models import SourceItem
from src.agents.fusionsearch.prompts import GENERATE_ANSWER_PROMPT
from src.agents.fusionsearch.utils import format_document_for_context
from src.agents.graphsearch.prompts import GRAPH_GENERATE_ANSWER_PROMPT
from src.domain.search.schemas import SearchDocument


_VERIFIER = CitationVerifier()


def _validate_citations(answer: str, sources: list[SourceItem]):
    return _VERIFIER.verify(answer, sources)


def _source(title: str, arxiv_id: str) -> SourceItem:
    return SourceItem(
        arxiv_id=arxiv_id,
        title=title,
        authors=["Author"],
        url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        relevance_score=0.9,
    )


class TestCitationValidation:
    def test_valid_arxiv_source_citations(self):
        # Exact match
        sources = [_source("Attention Is All You Need", "1706.03762")]
        result = _validate_citations("Transformers use self-attention [Source: 1706.03762].", sources)
        assert result.is_trustworthy is True
        assert result.total_citations == 1
        assert result.valid_citations == ["1706.03762"]
        assert result.invalid_citations == []

        # Case-insensitive tag, extra whitespace/newlines, unversioned citation vs versioned source
        versioned_sources = [_source("Recent Paper", "2609.21059v1")]
        result = _validate_citations("Finding [source:  2609.21059\n].", versioned_sources)
        assert result.is_trustworthy is True
        assert result.total_citations == 1
        assert result.valid_citations == ["2609.21059"]
        assert result.invalid_citations == []

        # Versioned citation vs unversioned source
        unversioned_sources = [_source("Recent Paper", "2609.21059")]
        result = _validate_citations("Finding [Source: 2609.21059v1].", unversioned_sources)
        assert result.is_trustworthy is True
        assert result.total_citations == 1
        assert result.valid_citations == ["2609.21059v1"]
        assert result.invalid_citations == []

        # Legacy arXiv ID with version normalization
        legacy_sources = [_source("Classic CS Paper", "cs/0101001v2")]
        result = _validate_citations("Legacy finding [Source: cs/0101001].", legacy_sources)
        assert result.is_trustworthy is True
        assert result.total_citations == 1
        assert result.valid_citations == ["cs/0101001"]
        assert result.invalid_citations == []

        # Multiple and repeated citations
        multi_sources = [
            _source("Attention Is All You Need", "1706.03762"),
            _source("BERT", "1810.04805"),
        ]
        result = _validate_citations(
            "Claim A [Source: 1706.03762]. Claim B [Source: 1810.04805]. Claim C [Source: 1706.03762].",
            multi_sources,
        )
        assert result.is_trustworthy is True
        assert result.total_citations == 3
        assert result.valid_citations == ["1706.03762", "1810.04805", "1706.03762"]
        assert result.invalid_citations == []

        # Mentioning another paper's bare arXiv ID in prose alongside a valid [Source: ...] tag
        result = _validate_citations(
            "Building on 1409.0473, self-attention replaces recurrence [Source: 1706.03762].",
            sources,
        )
        assert result.is_trustworthy is True
        assert result.total_citations == 1
        assert result.valid_citations == ["1706.03762"]
        assert result.invalid_citations == []

    def test_rejects_title_and_non_arxiv_source_citations(self):
        sources = [_source("Attention Is All You Need", "1706.03762")]

        # Retrieved paper title inside [Source: ...] must be rejected
        result = _validate_citations(
            "Transformers use self-attention [Source: Attention Is All You Need].",
            sources,
        )
        assert result.is_trustworthy is False
        assert result.total_citations == 1
        assert result.valid_citations == []
        assert result.invalid_citations == ["Attention Is All You Need"]

        # arXiv ID combined with title must be rejected
        result = _validate_citations(
            "Transformers use self-attention [Source: 1706.03762 - Attention Is All You Need].",
            sources,
        )
        assert result.is_trustworthy is False
        assert result.total_citations == 1
        assert result.valid_citations == []
        assert result.invalid_citations == ["1706.03762 - Attention Is All You Need"]

        # Title combined with parenthesized arXiv ID must be rejected
        result = _validate_citations(
            "Transformers use self-attention [Source: Attention Is All You Need (1706.03762)].",
            sources,
        )
        assert result.is_trustworthy is False
        assert result.total_citations == 1
        assert result.valid_citations == []
        assert result.invalid_citations == ["Attention Is All You Need (1706.03762)"]

        # Empty [Source: ] payload must be rejected
        result = _validate_citations(
            "Transformers use self-attention [Source: ].",
            sources,
        )
        assert result.is_trustworthy is False
        assert result.total_citations == 1
        assert result.valid_citations == []
        assert result.invalid_citations == [""]

        # Multiline title payload inside [Source: ...] must be captured and rejected
        result = _validate_citations(
            "Transformers use self-attention [Source: Attention Is\nAll You Need].",
            sources,
        )
        assert result.is_trustworthy is False
        assert result.total_citations == 1
        assert result.valid_citations == []
        assert result.invalid_citations == ["Attention Is\nAll You Need"]

    def test_rejects_unretrieved_or_mixed_source_citations(self):
        sources = [_source("Attention Is All You Need", "1706.03762")]

        # Valid arXiv ID syntax, but not in retrieved sources
        result = _validate_citations("Unretrieved claim [Source: 9999.99999].", sources)
        assert result.is_trustworthy is False
        assert result.total_citations == 1
        assert result.valid_citations == []
        assert result.invalid_citations == ["9999.99999"]

        # Mix of valid arXiv ID and invalid title citation
        result = _validate_citations(
            "Claim A [Source: 1706.03762]. Claim B [Source: Attention Is All You Need].",
            sources,
        )
        assert result.is_trustworthy is False
        assert result.total_citations == 2
        assert result.valid_citations == ["1706.03762"]
        assert result.invalid_citations == ["Attention Is All You Need"]

        # Mix of valid arXiv ID and multiline invalid title citation must not bypass validation
        result = _validate_citations(
            "Point 1 [Source: 1706.03762]. Point 2 [Source: Attention Is\nAll You Need].",
            sources,
        )
        assert result.is_trustworthy is False
        assert result.total_citations == 2
        assert result.valid_citations == ["1706.03762"]
        assert result.invalid_citations == ["Attention Is\nAll You Need"]

        # Empty retrieved sources list
        result = _validate_citations("Claim [Source: 1706.03762].", [])
        assert result.is_trustworthy is False
        assert result.total_citations == 1
        assert result.valid_citations == []
        assert result.invalid_citations == ["1706.03762"]

    def test_missing_or_bare_arxiv_citations_not_trustworthy(self):
        sources = [_source("Attention Is All You Need", "1706.03762")]

        # Bare arXiv ID without [Source: ...] tag does not satisfy citation validation
        result = _validate_citations("See paper 1706.03762 for details.", sources)
        assert result.is_trustworthy is False
        assert result.total_citations == 0
        assert result.valid_citations == []
        assert result.invalid_citations == []

        # No citations at all
        result = _validate_citations("Transformers use self-attention mechanisms.", sources)
        assert result.is_trustworthy is False
        assert result.total_citations == 0
        assert result.valid_citations == []
        assert result.invalid_citations == []

    def test_detects_insufficient_information_answer(self):
        answer = "I don't have sufficient information to answer this question."

        assert _VERIFIER.indicates_insufficient_information(answer) is True


class TestCitationPromptsAndContext:
    def test_fusionsearch_prompt_requires_arxiv_id_source_citation(self):
        assert "[Source: <arXiv ID>]" in GENERATE_ANSWER_PROMPT
        assert "[Source: 1706.03762]" in GENERATE_ANSWER_PROMPT
        assert "[Source: <paper title>]" not in GENERATE_ANSWER_PROMPT
        assert "NEVER include the paper title" in GENERATE_ANSWER_PROMPT

    def test_graphsearch_prompt_requires_arxiv_id_source_citation(self):
        assert "[Source: <arXiv ID>]" in GRAPH_GENERATE_ANSWER_PROMPT
        assert "[Source: 1706.03762]" in GRAPH_GENERATE_ANSWER_PROMPT
        assert "use paper titles or arXiv IDs" not in GRAPH_GENERATE_ANSWER_PROMPT
        assert "NEVER include paper titles" in GRAPH_GENERATE_ANSWER_PROMPT

    def test_format_document_for_context_leads_with_arxiv_id(self):
        document = SearchDocument(
            rank=1,
            arxiv_id="1706.03762",
            title="Attention Is All You Need",
            authors="Ashish Vaswani, Noam Shazeer",
            section_name="Introduction",
            chunk_text="Self-attention relates different positions of a single sequence.",
            score=0.95,
        )

        formatted = format_document_for_context(document, index=1)
        lines = formatted.splitlines()

        assert lines[0] == "[Document 1] arXiv ID: 1706.03762"
        assert "Title: Attention Is All You Need" in formatted
        assert "Authors: Ashish Vaswani, Noam Shazeer" in formatted
        assert "Section: Introduction" in formatted
        assert "Content:\nSelf-attention relates different positions of a single sequence." in formatted
