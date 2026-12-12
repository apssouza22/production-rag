import logging
from typing import Optional

from langchain_core.language_models import BaseChatModel

from src.agents.fusionsearch.agentic_rag import AgenticRAGService
from src.agents.graphsearch.service import GraphSearchService
from src.agents.knowledgerouter.handlers import knowledge_router_error_handler
from src.agents.texttosql.service import TextToSQLService
from src.platform.graph import END, START, GraphBuilder, Send
from src.platform.graph.policies import (
    build_llm_timeout,
    build_retry_policy,
)

from .classify_decisions import classify_knowledge_sources
from .config import KnowledgeRouterConfig
from .prompts import SYNTHESIZE_SYSTEM_PROMPT
from .state import AgentInput, AgentOutput, RouterState

logger = logging.getLogger(__name__)


class KnowledgeRouterGraph:
    """Builds and compiles the LangGraph knowledge router workflow."""

    def __init__(
        self,
        router_model: BaseChatModel,
        synthesis_model: BaseChatModel,
        agentic_rag_service: AgenticRAGService,
        text_to_sql_service: TextToSQLService,
        config: KnowledgeRouterConfig,
        graph_search_service: Optional[GraphSearchService] = None,
    ):
        self.router_model = router_model
        self.synthesis_model = synthesis_model
        self.agentic_rag_service = agentic_rag_service
        self.text_to_sql_service = text_to_sql_service
        self.config = config
        self.graph_search_service = graph_search_service

    async def classify_query(self, state: RouterState) -> dict:
        """Classify query and determine which agents to invoke."""
        classifications = await classify_knowledge_sources(
            state["query"],
            self.config.settings,
            self.config.router_model,
            router_chat_model=self.router_model,
        )
        if not classifications:
            logger.info("No classifications returned, defaulting to documents source")
            classifications = [{"source": "documents", "query": state["query"]}]

        logger.info(
            "Classified query into %d source(s): %s",
            len(classifications),
            [item["source"] for item in classifications],
        )
        return {"classifications": classifications}

    def route_to_agents(self, state: RouterState) -> list[Send]:
        """Fan out to agents based on classifications."""
        sends: list[Send] = []
        for item in state["classifications"]:
            sends.append(Send(item["source"], {"query": item["query"]}))
            if item["source"] == "documents" and self.graph_search_service is not None:
                sends.append(Send("graph", {"query": item["query"]}))
        return sends

    async def query_documents(self, state: AgentInput) -> dict:
        """Query the agentic RAG service for paper content."""
        logger.info("Querying documents agent: %s", state["query"][:100])
        result = await self.agentic_rag_service.ask(query=state["query"])
        sources = result.get("sources", [])
        source_urls = [source.get("url", source) if isinstance(source, dict) else str(source) for source in sources]
        return {
            "results": [
                {
                    "source": "documents",
                    "result": result.get("answer", "No answer generated."),
                    "metadata": {
                        "sources": source_urls,
                        "retrieval_attempts": result.get("retrieval_attempts", 0),
                        "reasoning_steps": result.get("reasoning_steps", []),
                    },
                }
            ]
        }

    async def query_graph(self, state: AgentInput) -> dict:
        """Query graphsearch as a parallel companion when documents are routed."""
        if self.graph_search_service is None:
            return {"results": []}

        logger.info("Querying graph companion agent: %s", state["query"][:100])
        result = await self.graph_search_service.ask(query=state["query"])
        sources = result.get("sources", [])
        source_urls = [source if isinstance(source, str) else str(source) for source in sources]
        return {
            "results": [
                {
                    "source": "graph",
                    "result": result.get("answer", "No answer generated."),
                    "metadata": {
                        "sources": source_urls,
                        "search_mode": result.get("search_mode"),
                        "entities_count": result.get("entities_count", 0),
                        "relations_count": result.get("relations_count", 0),
                        "paths_count": result.get("paths_count", 0),
                        "high_level_keywords": result.get("high_level_keywords", []),
                        "low_level_keywords": result.get("low_level_keywords", []),
                        "retrieval_attempts": result.get("retrieval_attempts", 0),
                        "reasoning_steps": result.get("reasoning_steps", []),
                        "abstained": bool(result.get("abstained")),
                        "response_status": result.get("response_status"),
                    },
                }
            ]
        }

    async def query_database(self, state: AgentInput) -> dict:
        """Query the text-to-SQL service for structured metadata."""
        logger.info("Querying database agent: %s", state["query"][:100])
        result = await self.text_to_sql_service.ask(query=state["query"])
        return {
            "results": [
                {
                    "source": "database",
                    "result": result.get("answer", "No answer generated."),
                    "metadata": {
                        "sql_queries": result.get("sql_queries", []),
                        "reasoning_steps": result.get("reasoning_steps", []),
                    },
                }
            ]
        }

    @staticmethod
    def _graph_result_unusable(item: AgentOutput) -> bool:
        meta = item.get("metadata") or {}
        return bool(meta.get("abstained") or meta.get("failed"))

    @classmethod
    def filter_results_for_synthesis(cls, results: list[AgentOutput]) -> list[AgentOutput]:
        """Drop abstained or failed graph companion output when other sources succeeded."""
        if not results:
            return []

        non_graph = [item for item in results if item["source"] != "graph"]
        graph_usable = [
            item for item in results if item["source"] == "graph" and not cls._graph_result_unusable(item)
        ]

        if non_graph:
            return non_graph + graph_usable
        if graph_usable:
            return graph_usable
        return []

    async def synthesize_results(self, state: RouterState) -> dict:
        """Combine results from all agents into a coherent answer."""
        usable = self.filter_results_for_synthesis(state["results"])
        if not usable:
            return {"final_answer": "No results found from any knowledge source."}

        if len(usable) == 1:
            return {"final_answer": usable[0]["result"]}

        formatted = [f"**From {item['source'].title()}:**\n{item['result']}" for item in usable]

        synthesis_response = await self.synthesis_model.ainvoke(
            [
                {
                    "role": "system",
                    "content": SYNTHESIZE_SYSTEM_PROMPT.format(query=state["query"]),
                },
                {"role": "user", "content": "\n\n".join(formatted)},
            ]
        )

        content = synthesis_response.content if hasattr(synthesis_response, "content") else str(synthesis_response)
        return {"final_answer": content}

    def _configure_fault_tolerance(self, workflow: GraphBuilder) -> None:
        ft = self.config.fault_tolerance
        if ft.enabled:
            workflow.set_node_defaults(
                retry_policy=build_retry_policy(ft),
                timeout=build_llm_timeout(ft),
                error_handler=knowledge_router_error_handler,
            )

    def compile(self):
        workflow = GraphBuilder(RouterState)
        self._configure_fault_tolerance(workflow)

        agent_targets: list[str] = ["documents", "database"]
        if self.graph_search_service is not None:
            agent_targets.append("graph")

        workflow.add_node("classify", self.classify_query)
        workflow.add_node("documents", self.query_documents)
        workflow.add_node("database", self.query_database)
        if self.graph_search_service is not None:
            workflow.add_node("graph", self.query_graph)
        workflow.add_node("synthesize", self.synthesize_results)

        workflow.add_edge(START, "classify")
        workflow.add_conditional_edges("classify", self.route_to_agents, agent_targets)
        workflow.add_edge("documents", "synthesize")
        workflow.add_edge("database", "synthesize")
        if self.graph_search_service is not None:
            workflow.add_edge("graph", "synthesize")
        workflow.add_edge("synthesize", END)

        logger.info(
            "Knowledge router graph compiled successfully (model=%s, graph_companion=%s)",
            self.config.model,
            self.graph_search_service is not None,
        )
        return workflow.compile()


def build_knowledge_router_graph(
    router_model: BaseChatModel,
    synthesis_model: BaseChatModel,
    agentic_rag_service: AgenticRAGService,
    text_to_sql_service: TextToSQLService,
    config: KnowledgeRouterConfig,
    graph_search_service: Optional[GraphSearchService] = None,
):
    """Build the LangGraph knowledge router workflow."""
    return KnowledgeRouterGraph(
        router_model=router_model,
        synthesis_model=synthesis_model,
        agentic_rag_service=agentic_rag_service,
        text_to_sql_service=text_to_sql_service,
        config=config,
        graph_search_service=graph_search_service,
    ).compile()