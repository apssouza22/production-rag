"""Bridge EvalJudgeSettings to the application DecisionsClient."""

from src.config import Settings
from src.platform.decisions import DecisionsClient

from evals.core.eval_settings import EvalJudgeSettings


def eval_judge_settings_to_app_settings(judge: EvalJudgeSettings) -> Settings:
    """Map evaluation harness env vars onto application Settings for decisions."""
    api_key = judge.evaluation_api_key or judge.openai_api_key
    return Settings(
        openai_api_key=api_key,
        openai_base_url=judge.evaluation_base_url,
        agent_model=judge.evaluation_llm,
        decisions_model="",
        decisions_provider="openai",
    )


def make_eval_decisions_client(judge: EvalJudgeSettings) -> DecisionsClient:
    """Create a DecisionsClient wired to evaluation_llm and evaluation API credentials."""
    app_settings = eval_judge_settings_to_app_settings(judge)
    return DecisionsClient(app_settings, judge.evaluation_llm)