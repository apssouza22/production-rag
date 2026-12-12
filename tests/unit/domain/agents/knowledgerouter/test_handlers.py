import pytest
from src.agents.knowledgerouter.handlers import knowledge_router_error_handler
from src.platform.graph import Command, NodeError


@pytest.mark.asyncio
async def test_graph_node_failure_routes_to_synthesize_with_failed_metadata() -> None:
    state = {
        "query": "Explain transformers",
        "classifications": [],
        "results": [],
        "final_answer": "",
    }
    error = NodeError(node="graph", error=RuntimeError("kg down"))
    command: Command = await knowledge_router_error_handler(state, error)
    assert command.goto == "synthesize"
    graph_result = command.update["results"][0]
    assert graph_result["source"] == "graph"
    assert graph_result["metadata"]["failed"] is True