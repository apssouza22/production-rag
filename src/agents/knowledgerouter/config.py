from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.platform.graph.config import FaultToleranceConfig


class KnowledgeRouterConfig(BaseModel):
    """Configuration for the knowledge router LangGraph agent."""

    model: str = "gpt-5.6-luna"
    router_model: str = "gpt-5.6-luna"
    temperature: float = 0.0
    fault_tolerance: FaultToleranceConfig = Field(default_factory=FaultToleranceConfig)
    settings: Settings = Field(default_factory=get_settings)
