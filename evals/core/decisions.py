"""Bridge RagEvalSettings to the application DecisionsClient."""

from src.config import Settings
from src.platform.decisions import DecisionsClient

from evals.rag_evals.config import RagEvalSettings


def rag_eval_settings_to_app_settings(rag: RagEvalSettings) -> Settings:
    """Map evaluation harness env vars onto application Settings for decisions."""
    api_key = rag.evaluation_api_key or rag.openai_api_key
    return Settings(
        openai_api_key=api_key,
        openai_base_url=rag.evaluation_base_url,
        agent_model=rag.evaluation_llm,
        decisions_model="",
        decisions_provider="openai",
    )


def make_eval_decisions_client(rag: RagEvalSettings) -> DecisionsClient:
    """Create a DecisionsClient wired to evaluation_llm and evaluation API credentials."""
    app_settings = rag_eval_settings_to_app_settings(rag)
    return DecisionsClient(app_settings, rag.evaluation_llm)