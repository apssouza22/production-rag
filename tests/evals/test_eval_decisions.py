"""Eval harness bridge to DecisionsClient."""

from unittest.mock import patch

from evals.core.decisions import make_eval_decisions_client, rag_eval_settings_to_app_settings
from evals.rag_evals.config import RagEvalSettings


def test_make_eval_decisions_client_uses_evaluation_credentials() -> None:
    rag = RagEvalSettings(
        evaluation_llm="gpt-test",
        evaluation_api_key="eval-key",
        evaluation_base_url="https://eval.example/v1",
    )
    app = rag_eval_settings_to_app_settings(rag)
    assert app.openai_api_key == "eval-key"
    assert app.openai_base_url == "https://eval.example/v1"
    assert app.agent_model == "gpt-test"

    with patch("evals.core.decisions.DecisionsClient") as client_cls:
        make_eval_decisions_client(rag)
        client_cls.assert_called_once_with(app, "gpt-test")