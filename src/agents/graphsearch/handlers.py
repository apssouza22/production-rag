import logging
from typing import TYPE_CHECKING

from src.platform.graph import Command, NodeError
from src.platform.graph.metadata import fault_metadata

if TYPE_CHECKING:
    from src.agents.graphsearch.state import AgentState

logger = logging.getLogger(__name__)


async def route_graph_search_failure(state: "AgentState", error: NodeError) -> Command:
    """Route exhausted graphsearch node failures to the graceful fallback node."""
    fault = fault_metadata(error)
    logger.error("GraphSearch node '%s' failed after retries: %s", error.node, error.error)

    metadata = dict(state.get("metadata") or {})
    metadata["fault_tolerance"] = fault

    return Command(update={"metadata": metadata}, goto="handle_failure")