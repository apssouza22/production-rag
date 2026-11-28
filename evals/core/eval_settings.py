"""Shared evaluation harness settings for judge LLMs and metric backends."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from evals.experiments.config import ExperimentSettings

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = REPO_ROOT / ".env"


class EvalJudgeSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[".env", str(ENV_FILE_PATH)],
        extra="ignore",
        frozen=True,
        case_sensitive=False,
        populate_by_name=True,
    )

    evaluation_llm: str = "gpt-6-luna"
    evaluation_base_url: str = "https://api.openai.com/v1"
    evaluation_api_key: str = ""

    judge_backend: Literal["decisions", "ragas"] = Field(
        default="decisions",
        validation_alias=AliasChoices(
            "judge_backend",
            "rag_eval_judge_backend",
            "experiment_judge_backend",
        ),
    )
    max_concurrency: int = Field(
        default=3,
        ge=1,
        le=50,
        validation_alias=AliasChoices("max_concurrency", "rag_eval_max_concurrency"),
    )

    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")

    @classmethod
    def from_experiment(cls, experiment: "ExperimentSettings") -> "EvalJudgeSettings":
        return cls(
            evaluation_llm=experiment.evaluation_llm,
            evaluation_base_url=experiment.evaluation_base_url,
            evaluation_api_key=experiment.evaluation_api_key,
            openai_api_key=experiment.openai_api_key,
            judge_backend=experiment.experiment_judge_backend,
        )


def get_eval_judge_settings() -> EvalJudgeSettings:
    return EvalJudgeSettings()