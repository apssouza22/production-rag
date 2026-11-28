"""Eval harness bridge to DecisionsClient."""

from unittest.mock import patch

from evals.core.decisions import eval_judge_settings_to_app_settings, make_eval_decisions_client
from evals.core.eval_settings import EvalJudgeSettings


def test_make_eval_decisions_client_uses_evaluation_credentials() -> None:
    judge = EvalJudgeSettings(
        evaluation_llm="gpt-test",
        evaluation_api_key="eval-key",
        evaluation_base_url="https://eval.example/v1",
    )
    app = eval_judge_settings_to_app_settings(judge)
    assert app.openai_api_key == "eval-key"
    assert app.openai_base_url == "https://eval.example/v1"
    assert app.agent_model == "gpt-test"

    with patch("evals.core.decisions.DecisionsClient") as client_cls:
        make_eval_decisions_client(judge)
        client_cls.assert_called_once_with(app, "gpt-test")