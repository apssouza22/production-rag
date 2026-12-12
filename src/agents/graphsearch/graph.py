import logging
import time
from typing import Dict, List, Optional, Union

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from src.agents.fusionsearch.abstention_decisions import decide_answer_judgement
from src.agents.fusionsearch.citations import answer_indicates_insufficient_information, validate_citations
from src.agents.fusionsearch.grading_decisions import decide_grade_documents
from src.agents.fusionsearch.models import AnswerJudgement, GradingResult, SourceItem
from src.agents.graphsearch.config import GraphConfig
from src.agents.graphsearch.context import Context
from src.agents.graphsearch.handlers import route_graph_search_failure
from src.agents.graphsearch.prompts import (
    ABSTENTION_CITATION_MESSAGE,
    ABSTENTION_JUDGE_MESSAGE,
    ABSTENTION_MAX_ATTEMPTS_MESSAGE,
    ABSTENTION_RETRIEVAL_MESSAGE,
    GRAPH_GENERATE_ANSWER_PROMPT,
    PARTIAL_ANSWER_NOTE,
    REWRITE_PROMPT,
)
from src.agents.graphsearch.state import AgentState
from src.agents.graphsearch.tools import create_kg_retriever_tool
from src.agents.graphsearch.utils import get_latest_context, get_latest_query, get_latest_retrieval_payload
from src.config import ReasoningEffort
from src.domain.kg.dual_level_retrieval import DualLevelKGRetrievalService
from src.domain.kg.schemas import KgEntityHit, KgPathHit, KgRelationHit
from src.platform.graph import END, START, GraphBuilder, tools_condition
from src.platform.graph.policies import (
    build_llm_timeout,
    build_retry_policy,
    build_tool_retry_policy,
    build_tool_timeout,
)
from src.platform.langfuse.client import LangfuseTracer
from src.platform.llm.chat_model import make_chat_model
from src.platform.middleware import MiddlewareManager

logger = logging.getLogger(__name__)


class QueryRewriteOutput(BaseModel):
    rewritten_query: str = Field(description="Improved query for KG retrieval")
    reasoning: str = Field(description="Brief explanation of changes")


class GraphSearchGraph:
    """Builds and compiles the graphsearch KG workflow."""

    def __init__(
        self,
        kg_retrieval_service: DualLevelKGRetrievalService,
        config: GraphConfig,
        langfuse_tracer: Optional[LangfuseTracer] = None,
    ):
        self.kg_retrieval_service = kg_retrieval_service
        self.config = config
        self.langfuse_tracer = langfuse_tracer
        self._trace = None
        self._model_name: Optional[str] = None

    def prepare_request(self, *, model: Optional[str] = None, trace=None) -> None:
        self._trace = trace
        self._model_name = model

    @property
    def model_name(self) -> str:
        return self._model_name or self.config.model

    @property
    def tracing_enabled(self) -> bool:
        return self._trace is not None and self.langfuse_tracer is not None and self.langfuse_tracer.client is not None

    @property
    def _reasoning_effort(self) -> ReasoningEffort | None:
        return self.config.reasoning_effort

    def _create_node_span(self, name: str, input_data: dict, metadata: Optional[dict] = None):
        if not self.tracing_enabled:
            return None
        try:
            return self.langfuse_tracer.create_span(
                trace=self._trace,
                name=name,
                input_data=input_data,
                metadata=metadata,
            )
        except Exception as exc:
            logger.warning("Failed to create span for %s: %s", name, exc)
            return None

    def _end_node_span(
        self,
        span,
        output: dict,
        metadata: Optional[dict] = None,
        level: Optional[str] = None,
    ) -> None:
        if not span:
            return
        if level:
            self.langfuse_tracer.update_span(span, output=output, metadata=metadata, level=level)
            self.langfuse_tracer.end_span(span)
            return
        self.langfuse_tracer.end_span(span, output=output, metadata=metadata)

    async def retrieve(self, state: AgentState) -> Dict[str, Union[int, str, list]]:
        logger.info("NODE: retrieve (graphsearch)")
        start_time = time.time()
        messages = state["messages"]
        question = get_latest_query(messages)
        current_attempts = state.get("retrieval_attempts", 0)
        max_attempts = self.config.max_retrieval_attempts

        updates: dict = {}
        if state.get("original_query") is None:
            updates["original_query"] = question

        span = self._create_node_span(
            "kg_retrieval_initiation",
            {"query": question, "attempt": current_attempts + 1, "max_attempts": max_attempts},
            {"node": "retrieve"},
        )

        if current_attempts >= max_attempts:
            if span:
                self._end_node_span(
                    span,
                    {"status": "max_attempts_reached", "abstained": True},
                    {"execution_time_ms": (time.time() - start_time) * 1000},
                )
            return {
                **updates,
                "messages": [AIMessage(content=ABSTENTION_MAX_ATTEMPTS_MESSAGE)],
                "abstained": True,
                "abstention_reason": "max_retrieval_attempts_exhausted",
                "response_status": "abstained_retrieval",
                "retrieval_confidence": 0.0,
            }

        new_attempt_count = current_attempts + 1
        updates["retrieval_attempts"] = new_attempt_count
        tool_args: dict[str, object] = {"query": question}
        if self.config.top_k_entities is not None:
            tool_args["top_k_entities"] = self.config.top_k_entities
        if self.config.top_k_relations is not None:
            tool_args["top_k_relations"] = self.config.top_k_relations

        updates["messages"] = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"retrieve_kg_{new_attempt_count}",
                        "name": "retrieve_kg_context",
                        "args": tool_args,
                    }
                ],
            )
        ]

        if span:
            self._end_node_span(
                span,
                {"status": "tool_call_created", "query": question, "attempt": new_attempt_count},
                {"execution_time_ms": (time.time() - start_time) * 1000},
            )

        return updates

    async def check_retrieval_score(self, state: AgentState) -> Dict[str, Union[str, float, list, bool]]:
        logger.info("NODE: check_retrieval_score")
        start_time = time.time()
        payload = get_latest_retrieval_payload(state["messages"])
        retrieval_confidence = float(payload.get("retrieval_confidence", 0.0))
        document_count = int(payload.get("document_count", 0))
        raw_sources = payload.get("sources", [])
        relevant_sources = [SourceItem(**source) if isinstance(source, dict) else source for source in raw_sources]
        kg_meta = payload.get("kg_metadata") or {}

        entities = [KgEntityHit(**item) for item in kg_meta.get("entities", []) if isinstance(item, dict)]
        relations = [KgRelationHit(**item) for item in kg_meta.get("relations", []) if isinstance(item, dict)]
        paths = [KgPathHit(**item) for item in kg_meta.get("paths", []) if isinstance(item, dict)]

        span = self._create_node_span(
            "kg_retrieval_confidence_assessment",
            {
                "retrieval_confidence": retrieval_confidence,
                "document_count": document_count,
                "threshold": self.config.retrieval_confidence_threshold,
            },
            {"node": "check_retrieval_score"},
        )

        below_threshold = document_count == 0 or retrieval_confidence < self.config.retrieval_confidence_threshold
        route = "abstain" if below_threshold else "grade_documents"

        if span:
            self._end_node_span(
                span,
                {
                    "routing_decision": route,
                    "retrieval_confidence": retrieval_confidence,
                    "document_count": document_count,
                    "below_threshold": below_threshold,
                },
                {"execution_time_ms": (time.time() - start_time) * 1000},
            )

        updates: Dict[str, Union[str, float, list, bool]] = {
            "retrieval_confidence": retrieval_confidence,
            "relevant_sources": relevant_sources,
            "routing_decision": route,
            "high_level_keywords": list(kg_meta.get("high_level_keywords") or []),
            "low_level_keywords": list(kg_meta.get("low_level_keywords") or []),
            "kg_entities": entities,
            "kg_relations": relations,
            "kg_paths": paths,
            "evidence_chunk_count": document_count,
        }
        if below_threshold:
            updates.update(
                {
                    "abstained": True,
                    "abstention_reason": "abstained_retrieval",
                    "response_status": "abstained_retrieval",
                }
            )

        return updates

    async def grade_documents(self, state: AgentState) -> Dict[str, str | list]:
        logger.info("NODE: grade_documents")
        start_time = time.time()
        question = get_latest_query(state["messages"])
        context = get_latest_context(state["messages"])

        span = self._create_node_span(
            "document_grading",
            {"query": question, "context_length": len(context) if context else 0},
            {"node": "grade_documents", "model": self.model_name},
        )

        if not context:
            if span:
                self._end_node_span(
                    span,
                    {"routing_decision": "rewrite_query", "reason": "no_context"},
                    {"execution_time_ms": (time.time() - start_time) * 1000},
                )
            return {"routing_decision": "rewrite_query", "grading_results": []}

        try:
            grading_response = await decide_grade_documents(
                question,
                context,
                self.config.settings,
                self.model_name,
                reasoning_effort=self._reasoning_effort,
            )
            is_relevant = grading_response.binary_score == "yes"
            grading_result = GradingResult(
                document_id="kg_retrieved_context",
                is_relevant=is_relevant,
                score=1.0 if is_relevant else 0.0,
                reasoning=grading_response.reasoning,
            )
        except Exception as exc:
            logger.error("LLM grading failed: %s, falling back to heuristic", exc)
            is_relevant = len(context.strip()) > 50
            grading_result = GradingResult(
                document_id="kg_retrieved_context",
                is_relevant=is_relevant,
                score=1.0 if is_relevant else 0.0,
                reasoning=f"Fallback heuristic (LLM failed): {'sufficient content' if is_relevant else 'insufficient content'}",
            )

        route = "generate_answer" if is_relevant else "rewrite_query"
        if span:
            self._end_node_span(
                span,
                {"routing_decision": route, "is_relevant": is_relevant},
                {"execution_time_ms": (time.time() - start_time) * 1000},
            )

        return {"routing_decision": route, "grading_results": [grading_result]}

    async def rewrite_query(self, state: AgentState) -> Dict[str, str | List]:
        logger.info("NODE: rewrite_query")
        original_question = state.get("original_query") or state["messages"][0].content

        try:
            llm = make_chat_model(
                self.config.settings,
                self.model_name,
                temperature=0.3,
                reasoning_effort=self._reasoning_effort,
            )
            structured_llm = llm.with_structured_output(QueryRewriteOutput)
            result: QueryRewriteOutput = await structured_llm.ainvoke(REWRITE_PROMPT.format(question=original_question))
            rewritten_query = (result.rewritten_query or "").strip()
            if not rewritten_query:
                raise ValueError("Empty rewritten query")
        except Exception as exc:
            logger.error("Failed to rewrite query: %s", exc)
            rewritten_query = f"{original_question} research paper arxiv machine learning"

        return {
            "messages": [HumanMessage(content=rewritten_query)],
            "rewritten_query": rewritten_query,
        }

    async def generate_answer(self, state: AgentState) -> Dict[str, List[AIMessage]]:
        logger.info("NODE: generate_answer")
        question = get_latest_query(state["messages"])
        context = get_latest_context(state["messages"]) or "No relevant knowledge graph context found."

        answer_prompt = GRAPH_GENERATE_ANSWER_PROMPT.format(context=context, question=question)
        llm = make_chat_model(
            self.config.settings,
            self.model_name,
            temperature=self.config.temperature,
            reasoning_effort=self._reasoning_effort,
        )
        try:
            response = await llm.ainvoke(answer_prompt)
            answer = response.content if hasattr(response, "content") else str(response)
        except Exception as exc:
            logger.error("LLM answer generation failed: %s", exc)
            answer = (
                "I apologize, but I encountered an error while generating the answer: "
                f"{exc}\n\nPlease try again or rephrase your question."
            )

        return {"messages": [AIMessage(content=answer)]}

    async def validate_answer(self, state: AgentState) -> Dict[str, Union[List[AIMessage], str, bool, dict]]:
        logger.info("NODE: validate_answer")
        question = get_latest_query(state["messages"])
        context = get_latest_context(state["messages"])
        relevant_sources = state.get("relevant_sources", [])
        answer = self._get_latest_ai_answer(state["messages"])

        citation_result = None
        if self.config.enable_citation_validation and not answer_indicates_insufficient_information(answer):
            citation_result = validate_citations(answer, relevant_sources)
            if not citation_result.is_trustworthy:
                return {
                    "messages": [AIMessage(content=ABSTENTION_CITATION_MESSAGE)],
                    "citation_validation": citation_result,
                    "abstained": True,
                    "abstention_reason": "abstained_citation",
                    "response_status": "abstained_citation",
                }

        judgement = None
        if self.config.enable_abstention_judge:
            judgement = await self._judge_answer(question, context, answer)
            unsupported = judgement.verdict == "unsupported"
            low_confidence = judgement.confidence < self.config.abstention_judge_threshold
            if unsupported or low_confidence:
                return {
                    "messages": [AIMessage(content=ABSTENTION_JUDGE_MESSAGE)],
                    "citation_validation": citation_result,
                    "answer_judgement": judgement,
                    "abstained": True,
                    "abstention_reason": "abstained_judge",
                    "response_status": "abstained_judge",
                }
            if judgement.verdict == "partial":
                answer = f"{answer}{PARTIAL_ANSWER_NOTE}"

        updates: Dict[str, Union[List[AIMessage], str, bool, dict]] = {
            "response_status": "answered",
            "abstained": False,
        }
        if citation_result is not None:
            updates["citation_validation"] = citation_result
        if judgement is not None:
            updates["answer_judgement"] = judgement
        if judgement is not None and judgement.verdict == "partial":
            updates["messages"] = [AIMessage(content=answer)]

        return updates

    async def abstain(self, state: AgentState) -> Dict[str, List[AIMessage]]:
        reason = state.get("abstention_reason") or "abstained_retrieval"
        message_by_reason = {
            "abstained_retrieval": ABSTENTION_RETRIEVAL_MESSAGE,
            "abstained_citation": ABSTENTION_CITATION_MESSAGE,
            "abstained_judge": ABSTENTION_JUDGE_MESSAGE,
            "max_retrieval_attempts_exhausted": ABSTENTION_MAX_ATTEMPTS_MESSAGE,
        }
        message = message_by_reason.get(reason, ABSTENTION_RETRIEVAL_MESSAGE)
        return {
            "messages": [AIMessage(content=message)],
            "abstained": True,
            "abstention_reason": reason,
            "response_status": reason if reason.startswith("abstained") else "abstained_retrieval",
        }

    async def _judge_answer(self, question: str, context: str, answer: str) -> AnswerJudgement:
        try:
            return await decide_answer_judgement(
                question,
                context,
                answer,
                self.config.settings,
                self.model_name,
                reasoning_effort=self._reasoning_effort,
            )
        except Exception as exc:
            logger.error("Answer judge failed: %s", exc)
            return AnswerJudgement(
                verdict="partial",
                confidence=0.5,
                reasoning=f"Judge fallback after error: {exc}",
            )

    @staticmethod
    def _get_latest_ai_answer(messages: list) -> str:
        for message in reversed(messages):
            if isinstance(message, AIMessage) and message.content:
                return message.content if isinstance(message.content, str) else str(message.content)
        return ""

    async def handle_failure(self, state: AgentState) -> Dict[str, List[AIMessage]]:
        fault = (state.get("metadata") or {}).get("fault_tolerance", {})
        failed_node = fault.get("failed_node", "unknown")
        response_text = (
            "I apologize, but I encountered a temporary issue while processing your request "
            f"at the '{failed_node}' step.\n\nPlease try again in a few moments."
        )
        return {"messages": [AIMessage(content=response_text)]}

    def _configure_fault_tolerance(self, workflow: GraphBuilder) -> tuple[dict, dict]:
        ft = self.config.fault_tolerance
        no_fault_tolerance: dict = {}
        fault_tolerance: dict = {}

        if ft.enabled:
            workflow.set_node_defaults(
                retry_policy=build_retry_policy(ft),
                timeout=build_llm_timeout(ft),
                error_handler=route_graph_search_failure,
            )
            no_fault_tolerance = {"retry_policy": None, "error_handler": None, "timeout": None}
            fault_tolerance = {
                "retry_policy": build_tool_retry_policy(ft),
                "timeout": build_tool_timeout(ft),
            }

        return no_fault_tolerance, fault_tolerance

    def compile(self, middleware_manager: Optional[MiddlewareManager] = None):
        logger.info("Building graphsearch workflow")

        workflow = GraphBuilder(AgentState, context_schema=Context)
        if middleware_manager is not None:
            workflow.set_middleware_manager(middleware_manager)

        retriever_tool = create_kg_retriever_tool(
            kg_retrieval_service=self.kg_retrieval_service,
            graph_config=self.config,
        )
        no_fault_tolerance, fault_tolerance = self._configure_fault_tolerance(workflow)

        (
            workflow.add_node("retrieve", self.retrieve)
            .add_tool_node("tool_retrieve", [retriever_tool], **fault_tolerance)
            .add_node("check_retrieval_score", self.check_retrieval_score)
            .add_node("grade_documents", self.grade_documents)
            .add_node("rewrite_query", self.rewrite_query)
            .add_node("generate_answer", self.generate_answer)
            .add_node("validate_answer", self.validate_answer)
            .add_node("abstain", self.abstain)
            .add_node("handle_failure", self.handle_failure, **no_fault_tolerance)
            .add_edge(START, "retrieve")
            .add_conditional_edges(
                "retrieve",
                tools_condition,
                {"tools": "tool_retrieve", END: END},
            )
            .add_edge("tool_retrieve", "check_retrieval_score")
            .add_conditional_edges(
                "check_retrieval_score",
                lambda state: state.get("routing_decision", "grade_documents"),
                {"grade_documents": "grade_documents", "abstain": "abstain"},
            )
            .add_conditional_edges(
                "grade_documents",
                lambda state: state.get("routing_decision", "generate_answer"),
                {"generate_answer": "generate_answer", "rewrite_query": "rewrite_query"},
            )
            .add_edge("rewrite_query", "retrieve")
            .add_edge("generate_answer", "validate_answer")
            .add_edge("validate_answer", END)
            .add_edge("abstain", END)
            .add_edge("handle_failure", END)
        )

        return workflow.compile()