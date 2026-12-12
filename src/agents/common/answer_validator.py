"""Post-generation answer validation: citation checks and abstention judge."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Dict, List, Protocol, Union

from langchain_core.messages import AIMessage

from src.agents.common.grounding_answer_evaluator import decide_answer_judgement
from src.agents.common.schemas import AnswerJudgement, CitationValidationResult
from src.config import ReasoningEffort, Settings

logger = logging.getLogger(__name__)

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


class RetrievedPaperSource(Protocol):
    """Minimal source shape required for citation membership checks."""

    arxiv_id: str | None


@dataclass(frozen=True)
class AnswerValidationConfig:
    """Immutable policy for answer validation and abstention messaging."""

    settings: Settings
    model: str
    reasoning_effort: ReasoningEffort | None
    abstention_judge_threshold: float
    citation_abstention_message: str
    judge_abstention_message: str
    partial_answer_note: str


@dataclass(frozen=True)
class AnswerValidationOutcome:
    """Structured result of answer validation before graph state is updated."""

    response_status: str
    abstained: bool
    abstention_reason: str | None = None
    citation_validation: CitationValidationResult | None = None
    answer_judgement: AnswerJudgement | None = None
    replacement_message: str | None = None
    revised_answer: str | None = None

    def to_graph_updates(self) -> Dict[str, Union[List[AIMessage], str, bool, dict]]:
        updates: Dict[str, Union[List[AIMessage], str, bool, dict]] = {
            "response_status": self.response_status,
            "abstained": self.abstained,
        }
        if self.abstention_reason is not None:
            updates["abstention_reason"] = self.abstention_reason
        if self.citation_validation is not None:
            updates["citation_validation"] = self.citation_validation
        if self.answer_judgement is not None:
            updates["answer_judgement"] = self.answer_judgement
        if self.replacement_message is not None:
            updates["messages"] = [AIMessage(content=self.replacement_message)]
        elif self.revised_answer is not None:
            updates["messages"] = [AIMessage(content=self.revised_answer)]
        return updates


class CitationVerifier:
    """Extracts and verifies ``[Source: ...]`` citations against retrieved arXiv IDs."""

    def indicates_insufficient_information(self, answer: str) -> bool:
        """Detect when the model appropriately declined to answer from context."""
        normalized = answer.lower()
        return any(marker in normalized for marker in INSUFFICIENT_INFO_MARKERS)

    @staticmethod
    def normalize_arxiv_id(arxiv_id: str) -> str:
        """Normalize an arXiv ID for membership matching (lowercase, strip version suffix)."""
        cleaned = arxiv_id.strip().lower()
        return ARXIV_VERSION_SUFFIX_PATTERN.sub("", cleaned)

    @staticmethod
    def is_valid_arxiv_id(value: str) -> bool:
        """Return True when ``value`` is strictly a single modern or legacy arXiv ID."""
        return STRICT_ARXIV_ID_PATTERN.fullmatch(value.strip()) is not None

    def extract_source_citations(self, answer: str) -> list[str]:
        """Extract raw citation payloads from ``[Source: <payload>]`` tags."""
        return [match.strip() for match in SOURCE_CITATION_PATTERN.findall(answer)]

    def verify(self, answer: str, sources: Sequence[RetrievedPaperSource]) -> CitationValidationResult:
        """Verify that every ``[Source: ...]`` citation is a retrieved paper's arXiv ID."""
        source_citations = self.extract_source_citations(answer)
        source_arxiv_ids = {self.normalize_arxiv_id(source.arxiv_id) for source in sources if source.arxiv_id}

        valid_citations: list[str] = []
        invalid_citations: list[str] = []

        for citation in source_citations:
            if self.is_valid_arxiv_id(citation) and self.normalize_arxiv_id(citation) in source_arxiv_ids:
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


class AnswerValidator:
    """Runs citation verification and a required LLM abstention judge on generated answers."""

    def __init__(
        self,
        config: AnswerValidationConfig,
        citation_verifier: CitationVerifier | None = None,
    ) -> None:
        self._config = config
        self._citation_verifier = citation_verifier or CitationVerifier()

    @property
    def citation_verifier(self) -> CitationVerifier:
        return self._citation_verifier

    async def validate(
        self,
        *,
        question: str,
        context: str,
        answer: str,
        relevant_sources: Sequence[RetrievedPaperSource],
        model_name: str | None = None,
    ) -> AnswerValidationOutcome:
        """Validate citations and judge grounding; may recommend abstention."""
        citation_result: CitationValidationResult | None = None
        working_answer = answer

        if not self._citation_verifier.indicates_insufficient_information(answer):
            citation_result = self._citation_verifier.verify(answer, relevant_sources)
            if not citation_result.is_trustworthy:
                return AnswerValidationOutcome(
                    response_status="abstained_citation",
                    abstained=True,
                    abstention_reason="abstained_citation",
                    citation_validation=citation_result,
                    replacement_message=self._config.citation_abstention_message,
                )

        judgement = await self._judge_answer(question, context, working_answer, model_name=model_name)
        unsupported = judgement.verdict == "unsupported"
        low_confidence = judgement.confidence < self._config.abstention_judge_threshold
        if unsupported or low_confidence:
            return AnswerValidationOutcome(
                response_status="abstained_judge",
                abstained=True,
                abstention_reason="abstained_judge",
                citation_validation=citation_result,
                answer_judgement=judgement,
                replacement_message=self._config.judge_abstention_message,
            )

        if judgement.verdict == "partial":
            working_answer = f"{working_answer}{self._config.partial_answer_note}"

        return AnswerValidationOutcome(
            response_status="answered",
            abstained=False,
            citation_validation=citation_result,
            answer_judgement=judgement,
            revised_answer=working_answer if judgement.verdict == "partial" else None,
        )

    async def _judge_answer(
        self,
        question: str,
        context: str,
        answer: str,
        *,
        model_name: str | None = None,
    ) -> AnswerJudgement:
        """Run the LLM abstention judge on a generated answer."""
        resolved_model = model_name or self._config.model
        try:
            return await decide_answer_judgement(
                question,
                context,
                answer,
                self._config.settings,
                resolved_model,
                reasoning_effort=self._config.reasoning_effort,
            )
        except Exception as exc:
            logger.error("Answer judge failed: %s, defaulting to partial/low-confidence", exc)
            return AnswerJudgement(
                verdict="partial",
                confidence=0.5,
                reasoning=f"Judge fallback after error: {exc}",
            )
