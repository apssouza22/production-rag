"""Guardrail middleware that validates query scope before graph execution."""

import logging
from typing import Optional, Protocol

from langchain_core.messages import AIMessage

from src.config import ReasoningEffort, Settings
from src.platform.langfuse.client import LangfuseTracer
from src.platform.middleware.types import AgentContext, AgentMiddleware, InvokeResult

from ..guardrail import build_out_of_scope_message, check_query_domain_scope
from ..utils import get_latest_query


class GuardrailConfig(Protocol):
    model: str
    settings: Settings
    guardrail_threshold: int
    reasoning_effort: ReasoningEffort | None

logger = logging.getLogger(__name__)


class GuardrailMiddleware(AgentMiddleware):
    """Runs guardrail validation in ``before_invoke``.

    When the query scores below the configured threshold the middleware
    short-circuits the pipeline and returns an out-of-scope response,
    skipping the LangGraph workflow entirely.
    """

    def __init__(
        self,
        config: GuardrailConfig,
        langfuse_tracer: Optional[LangfuseTracer] = None,
    ) -> None:
        self.config = config
        self.langfuse_tracer = langfuse_tracer

    async def before_invoke(self, ctx: AgentContext) -> Optional[InvokeResult]:
        query = get_latest_query(ctx.messages)
        model_name = ctx.config.get("model", self.config.model)
        trace = ctx.metadata.get("trace")

        result = await check_query_domain_scope(
            query=query,
            settings=self.config.settings,
            model_name=model_name,
            threshold=self.config.guardrail_threshold,
            reasoning_effort=self.config.reasoning_effort,
            langfuse_tracer=self.langfuse_tracer,
            trace=trace,
        )
        ctx.metadata["guardrail_result"] = result

        if result.score < self.config.guardrail_threshold:
            logger.info(
                "Guardrail rejected query (score=%s, threshold=%s)",
                result.score,
                self.config.guardrail_threshold,
            )
            return [AIMessage(content=build_out_of_scope_message(query))]

        logger.info(
            "Guardrail passed (score=%s, threshold=%s)",
            result.score,
            self.config.guardrail_threshold,
        )
        return None
