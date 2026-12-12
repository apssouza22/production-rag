import logging
import time
from typing import List, Optional

from langchain_core.messages import HumanMessage

from src.agents.fusionsearch.middleware import GuardrailMiddleware
from src.domain.kg.schemas import KgEntityHit, KgPathHit, KgRelationHit
from src.platform.langfuse.client import LangfuseTracer
from src.platform.langfuse.langfuse_tracing_middleware import LangfuseTracingMiddleware
from src.platform.middleware import (
    AgentContext,
    AgentPipeline,
    ErrorHandlingMiddleware,
    LoggingMiddleware,
    TrajectoryMiddleware,
)

from .config import GraphConfig
from .context import Context
from .graph import GraphSearchGraph

logger = logging.getLogger(__name__)


class GraphSearchService:
    """Agentic KG search service backed by a compiled LangGraph workflow."""

    def __init__(
        self,
        graph_builder: GraphSearchGraph,
        langfuse_tracer: Optional[LangfuseTracer] = None,
        graph_config: Optional[GraphConfig] = None,
    ):
        self.graph_builder = graph_builder
        self.langfuse_tracer = langfuse_tracer
        self.graph_config = graph_config or GraphConfig()

        self.middleware_pipeline = AgentPipeline(
            middlewares=[
                LangfuseTracingMiddleware(
                    langfuse_tracer=langfuse_tracer,
                    trace_name="graphsearch_request",
                    environment=self.graph_config.settings.environment,
                    build_trace_metadata=self._build_trace_metadata,
                    build_trace_output=self._build_trace_output,
                ),
                TrajectoryMiddleware(),
                GuardrailMiddleware(
                    config=self.graph_config,
                    langfuse_tracer=langfuse_tracer,
                ),
                LoggingMiddleware(),
                ErrorHandlingMiddleware(),
            ],
            invoke_fn=self._core_invoke,
        )
        self.graph = self.graph_builder.compile(middleware_manager=self.middleware_pipeline.manager)

        logger.info("GraphSearchService initialized (model=%s)", self.graph_config.model)

    async def ask(
        self,
        query: str,
        user_id: str = "api_user",
        model: Optional[str] = None,
        top_k_entities: Optional[int] = None,
        top_k_relations: Optional[int] = None,
    ) -> dict:
        if not query or len(query.strip()) == 0:
            raise ValueError("Query cannot be empty")

        model_to_use = model or self.graph_config.model
        if top_k_entities is not None:
            self.graph_config.top_k_entities = top_k_entities
        if top_k_relations is not None:
            self.graph_config.top_k_relations = top_k_relations

        return await self._run_workflow(query, model_to_use, user_id)

    async def _core_invoke(self, ctx: AgentContext) -> list:
        model_to_use = ctx.config["model"]
        trace = ctx.metadata.get("trace")

        state_input = {
            "messages": list(ctx.messages),
            "retrieval_attempts": 0,
            "guardrail_result": ctx.metadata.get("guardrail_result"),
            "routing_decision": None,
            "relevant_sources": [],
            "grading_results": [],
            "metadata": {},
            "original_query": None,
            "rewritten_query": None,
            "retrieval_confidence": None,
            "citation_validation": None,
            "answer_judgement": None,
            "abstained": False,
            "abstention_reason": None,
            "response_status": None,
            "high_level_keywords": [],
            "low_level_keywords": [],
            "kg_entities": [],
            "kg_relations": [],
            "kg_paths": [],
            "evidence_chunk_count": 0,
        }

        trace_id = getattr(trace, "trace_id", None) if trace else None
        self.graph_builder.prepare_request(model=model_to_use, trace=trace)
        runtime_context = Context(trace_id=trace_id)

        config = dict(ctx.config.get("graph_config", {}))
        result = await self.graph.ainvoke(
            state_input,
            config=config,
            context=runtime_context,
        )
        ctx.metadata["graph_result"] = result
        return result.get("messages", [])

    def _build_trace_metadata(self, ctx: AgentContext) -> dict:
        return dict(ctx.metadata.get("trace_metadata", {}))

    def _build_trace_output(self, ctx: AgentContext, result: list) -> dict:
        execution_time = time.time() - ctx.metadata.get("_trace_start_time", time.time())
        graph_result = ctx.metadata.get("graph_result")
        if graph_result is not None:
            answer = self._extract_answer(graph_result)
            sources = self._extract_sources(graph_result)
        else:
            answer = self._extract_answer({"messages": result})
            sources = []
        return {
            "answer": answer,
            "sources_count": len(sources),
            "execution_time": execution_time,
        }

    async def _run_workflow(self, query: str, model_to_use: str, user_id: str) -> dict:
        start_time = time.time()
        session_id = f"user_{user_id}_session_{int(time.time())}"

        ctx = AgentContext(
            messages=[HumanMessage(content=query)],
            session_id=session_id,
            user_id=None,
            config={"model": model_to_use, "graph_config": {"thread_id": session_id}},
            agent_name="graphsearch",
            metadata={
                "query": query,
                "user_id": user_id,
                "trace_metadata": {
                    "service": "graphsearch",
                    "model": model_to_use,
                },
            },
        )

        await self.middleware_pipeline.run(ctx)

        execution_time = time.time() - start_time
        guardrail_result = ctx.metadata.get("guardrail_result")
        graph_result = ctx.metadata.get("graph_result")

        if graph_result is not None:
            answer = self._extract_answer(graph_result)
            sources = self._extract_sources(graph_result)
            retrieval_attempts = graph_result.get("retrieval_attempts", 0)
            reasoning_steps = self._extract_reasoning_steps(graph_result, guardrail_result)
            fault_tolerance = graph_result.get("metadata", {}).get("fault_tolerance")
        else:
            answer = self._extract_answer({"messages": []})
            sources = []
            retrieval_attempts = 0
            reasoning_steps = self._extract_reasoning_steps({}, guardrail_result)
            fault_tolerance = None

        entities = self._coerce_entities(graph_result)
        relations = self._coerce_relations(graph_result)
        paths = self._coerce_paths(graph_result)
        high_level_keywords = list((graph_result or {}).get("high_level_keywords") or [])
        low_level_keywords = list((graph_result or {}).get("low_level_keywords") or [])
        chunks_used = int((graph_result or {}).get("evidence_chunk_count", 0))

        search_mode = "pathrag" if self.graph_config.settings.kg.path_retrieval_enabled else "kg"

        trace_id = ctx.metadata.get("trace_id")
        trajectory = ctx.metadata.get("trajectory")

        source_details = sources
        source_urls = self._extract_source_urls(graph_result) if graph_result else []

        return {
            "query": query,
            "answer": answer,
            "sources": source_urls or source_details,
            "source_details": source_details,
            "chunks_used": chunks_used,
            "search_mode": search_mode,
            "high_level_keywords": high_level_keywords,
            "low_level_keywords": low_level_keywords,
            "entities": [entity.model_dump() for entity in entities],
            "relations": [relation.model_dump() for relation in relations],
            "paths": [path.model_dump() for path in paths],
            "entities_count": len(entities),
            "relations_count": len(relations),
            "paths_count": len(paths),
            "reasoning_steps": reasoning_steps,
            "retrieval_attempts": retrieval_attempts,
            "rewritten_query": graph_result.get("rewritten_query") if graph_result else None,
            "execution_time": execution_time,
            "guardrail_score": guardrail_result.score if guardrail_result else None,
            "retrieval_confidence": graph_result.get("retrieval_confidence") if graph_result else None,
            "answer_confidence": self._extract_answer_confidence(graph_result),
            "citation_valid": self._extract_citation_valid(graph_result),
            "abstained": bool(graph_result.get("abstained")) if graph_result else False,
            "abstention_reason": graph_result.get("abstention_reason") if graph_result else None,
            "response_status": graph_result.get("response_status", "answered") if graph_result else "answered",
            "trace_id": trace_id,
            "fault_tolerance": fault_tolerance,
            "trajectory": trajectory.to_api_dict() if trajectory else None,
        }

    @staticmethod
    def _coerce_entities(graph_result: Optional[dict]) -> List[KgEntityHit]:
        if not graph_result:
            return []
        raw = graph_result.get("kg_entities") or []
        return [item if isinstance(item, KgEntityHit) else KgEntityHit(**item) for item in raw]

    @staticmethod
    def _coerce_relations(graph_result: Optional[dict]) -> List[KgRelationHit]:
        if not graph_result:
            return []
        raw = graph_result.get("kg_relations") or []
        return [item if isinstance(item, KgRelationHit) else KgRelationHit(**item) for item in raw]

    @staticmethod
    def _coerce_paths(graph_result: Optional[dict]) -> List[KgPathHit]:
        if not graph_result:
            return []
        raw = graph_result.get("kg_paths") or []
        return [item if isinstance(item, KgPathHit) else KgPathHit(**item) for item in raw]

    def _extract_answer(self, result: dict) -> str:
        messages = result.get("messages", [])
        if not messages:
            return "No answer generated."
        final_message = messages[-1]
        return final_message.content if hasattr(final_message, "content") else str(final_message)

    def _extract_sources(self, result: dict) -> List[dict]:
        sources = []
        for source in result.get("relevant_sources", []):
            if hasattr(source, "to_dict"):
                sources.append(source.to_dict())
            elif isinstance(source, dict):
                sources.append(source)
        return sources

    def _extract_source_urls(self, result: dict) -> List[str]:
        urls: List[str] = []
        for source in result.get("relevant_sources", []):
            if hasattr(source, "url"):
                urls.append(source.url)
            elif isinstance(source, dict) and source.get("url"):
                urls.append(source["url"])
        return urls

    @staticmethod
    def _extract_answer_confidence(result: Optional[dict]) -> Optional[float]:
        if not result:
            return None
        judgement = result.get("answer_judgement")
        if judgement is None:
            return None
        if hasattr(judgement, "confidence"):
            return judgement.confidence
        if isinstance(judgement, dict):
            return judgement.get("confidence")
        return None

    @staticmethod
    def _extract_citation_valid(result: Optional[dict]) -> Optional[bool]:
        if not result:
            return None
        citation_validation = result.get("citation_validation")
        if citation_validation is None:
            return None
        if hasattr(citation_validation, "is_trustworthy"):
            return citation_validation.is_trustworthy
        if isinstance(citation_validation, dict):
            return citation_validation.get("is_trustworthy")
        return None

    def _extract_reasoning_steps(self, result: dict, guardrail_result=None) -> List[str]:
        steps = []
        retrieval_attempts = result.get("retrieval_attempts", 0)
        grading_results = result.get("grading_results", [])

        if guardrail_result:
            steps.append(f"Validated query scope (score: {guardrail_result.score}/100)")
            if guardrail_result.score < self.graph_config.guardrail_threshold:
                steps.append("Query rejected as out of scope")
                return steps

        if retrieval_attempts > 0:
            steps.append(f"Retrieved knowledge graph context ({retrieval_attempts} attempt(s))")

        retrieval_confidence = result.get("retrieval_confidence")
        if retrieval_confidence is not None:
            steps.append(f"Retrieval confidence: {retrieval_confidence:.2f}")

        if result.get("abstained"):
            reason = result.get("abstention_reason") or result.get("response_status") or "unknown"
            steps.append(f"Abstained from answering ({reason})")
            return steps

        if grading_results:
            relevant_count = sum(1 for g in grading_results if g.is_relevant)
            steps.append(f"Graded KG context ({relevant_count} relevant)")

        if result.get("rewritten_query"):
            steps.append("Rewritten query for better KG retrieval")

        if result.get("messages"):
            steps.append("Generated answer from KG context")

        citation_validation = result.get("citation_validation")
        if citation_validation is not None:
            is_valid = (
                citation_validation.is_trustworthy
                if hasattr(citation_validation, "is_trustworthy")
                else citation_validation.get("is_trustworthy")
            )
            steps.append(f"Citation validation: {'passed' if is_valid else 'failed'}")

        answer_judgement = result.get("answer_judgement")
        if answer_judgement is not None:
            verdict = answer_judgement.verdict if hasattr(answer_judgement, "verdict") else answer_judgement.get("verdict")
            confidence = (
                answer_judgement.confidence if hasattr(answer_judgement, "confidence") else answer_judgement.get("confidence")
            )
            steps.append(f"Answer judge: {verdict} (confidence {confidence:.2f})")

        return steps