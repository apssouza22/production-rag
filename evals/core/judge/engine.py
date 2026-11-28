"""Eval judge engine: decisions first, structured chat fallback."""

import asyncio
import logging
from typing import TypeVar

from langchain_core.decisions import Choice, Noul
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel
from src.platform.decisions import DecisionsClient

from evals.core.decisions import make_eval_decisions_client
from evals.rag_evals.config import RagEvalSettings

from .prompts import RELEVANCE_LEVEL_CRITERIA, RELEVANCE_LEVEL_TO_RATING

StructuredOutput = TypeVar("StructuredOutput", bound=BaseModel)

logger = logging.getLogger(__name__)

NOUL_VERDICT_THRESHOLD = 0.5


class EvalJudgeEngine:
    """Shared decisions + structured output helper for RAG eval metrics."""

    def __init__(
        self,
        settings: RagEvalSettings,
        chat_model: BaseChatModel,
        *,
        decisions: DecisionsClient | None = None,
    ) -> None:
        self._settings = settings
        self._chat_model = chat_model
        self._decisions = decisions or make_eval_decisions_client(settings)
        self._semaphore = asyncio.Semaphore(settings.rag_eval_max_concurrency)

    async def noul_verdict(self, state: str, instructions: str, *, question_id: str = "verdict") -> int:
        """Return binary 0/1 from a Noul probability."""
        async with self._semaphore:
            try:
                response = await self._decisions.invoke(state, {question_id: Noul(instructions=instructions)})
                probability = DecisionsClient.require_noul(response, question_id)
                return 1 if probability >= NOUL_VERDICT_THRESHOLD else 0
            except Exception as exc:
                logger.warning("Noul decisions failed (%s), skipping verdict 0", exc)
                return 0

    async def dual_relevance_ratings(self, state: str, judge1_instructions: str, judge2_instructions: str) -> tuple[int, int]:
        """Return two relevance ratings on the 0–2 scale."""
        allowed = set(RELEVANCE_LEVEL_CRITERIA.keys())
        async with self._semaphore:
            try:
                response = await self._decisions.invoke(
                    state,
                    {
                        "judge1": Choice(instructions=judge1_instructions, criteria=RELEVANCE_LEVEL_CRITERIA),
                        "judge2": Choice(instructions=judge2_instructions, criteria=RELEVANCE_LEVEL_CRITERIA),
                    },
                )
                level1, _ = DecisionsClient.require_choice(response, "judge1", allowed)
                level2, _ = DecisionsClient.require_choice(response, "judge2", allowed)
                return RELEVANCE_LEVEL_TO_RATING[level1], RELEVANCE_LEVEL_TO_RATING[level2]
            except Exception as exc:
                logger.warning("Relevance decisions failed (%s), using fallback", exc)
                return await self._relevance_fallback(state, judge1_instructions, judge2_instructions)

    async def _relevance_fallback(
        self, state: str, judge1_instructions: str, judge2_instructions: str
    ) -> tuple[int, int]:
        from pydantic import BaseModel, Field

        class RelevanceRating(BaseModel):
            rating: int = Field(..., description="0, 1, or 2")

        r1 = await self.structured_generate(
            f"{judge1_instructions}\n\n{state}\nReturn rating 0, 1, or 2 only.",
            RelevanceRating,
        )
        r2 = await self.structured_generate(
            f"{judge2_instructions}\n\n{state}\nReturn rating 0, 1, or 2 only.",
            RelevanceRating,
        )
        return r1.rating, r2.rating

    async def structured_generate(self, prompt: str, output_model: type[StructuredOutput]) -> StructuredOutput:
        """Structured chat completion used for multi-field Ragas pipeline steps."""
        async with self._semaphore:
            structured = self._chat_model.with_structured_output(output_model)
            response = await structured.ainvoke(prompt)
            if isinstance(response, output_model):
                return response
            return output_model.model_validate(response)

    async def gather_verdicts(
        self,
        states: list[str],
        instructions: str,
        *,
        question_id: str = "verdict",
    ) -> list[int]:
        return list(await asyncio.gather(*(self.noul_verdict(state, instructions, question_id=question_id) for state in states)))