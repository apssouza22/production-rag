"""Async scorers implementing Ragas v2 metric pipelines with decisions."""

from evals.core.judge.engine import EvalJudgeEngine
from evals.core.judge.prompts import (
    CONTEXT_PRECISION_NOUL,
    CONTEXT_RELEVANCE_JUDGE1_INSTRUCTIONS,
    CONTEXT_RELEVANCE_JUDGE2_INSTRUCTIONS,
    claim_decomposition_prompt,
    context_precision_state,
    context_recall_prompt,
    format_decision_state,
    nli_batch_prompt,
    statement_generator_prompt,
)
from evals.core.judge.schemas import (
    ClaimDecompositionOutput,
    ContextRecallOutput,
    NLIStatementOutput,
    StatementGeneratorOutput,
)
from evals.core.judge.scoring import (
    average_precision,
    context_recall_ratio,
    context_relevance_edge_score,
    dual_judge_relevance_score,
    factual_f1_score,
    faithfulness_ratio,
)


async def score_context_relevance(engine: EvalJudgeEngine, user_input: str, contexts: list[str]) -> float:
    context = "\n".join(contexts)
    edge = context_relevance_edge_score(user_input, context)
    if edge is not None:
        return edge
    state = format_decision_state(question=user_input, context=context)
    r1, r2 = await engine.dual_relevance_ratings(
        state, CONTEXT_RELEVANCE_JUDGE1_INSTRUCTIONS, CONTEXT_RELEVANCE_JUDGE2_INSTRUCTIONS
    )
    return dual_judge_relevance_score(r1, r2)


async def score_context_precision(
    engine: EvalJudgeEngine,
    user_input: str,
    answer: str,
    contexts: list[str],
) -> float:
    states = [context_precision_state(user_input, chunk, answer) for chunk in contexts]
    verdicts = await engine.gather_verdicts(states, CONTEXT_PRECISION_NOUL)
    return average_precision(verdicts)


async def score_context_recall(
    engine: EvalJudgeEngine,
    user_input: str,
    reference: str,
    contexts: list[str],
) -> float:
    context = "\n".join(contexts)
    prompt = context_recall_prompt(user_input, context, reference)
    result = await engine.structured_generate(prompt, ContextRecallOutput)
    if not result.classifications:
        return float("nan")
    return context_recall_ratio([c.attributed for c in result.classifications])


async def score_faithfulness(
    engine: EvalJudgeEngine,
    user_input: str,
    response: str,
    contexts: list[str],
) -> float:
    statements_out = await engine.structured_generate(
        statement_generator_prompt(user_input, response),
        StatementGeneratorOutput,
    )
    if not statements_out.statements:
        return float("nan")
    context = "\n".join(contexts)
    nli = await engine.structured_generate(
        nli_batch_prompt(context, statements_out.statements),
        NLIStatementOutput,
    )
    if not nli.statements:
        return float("nan")
    faithful = sum(1 for row in nli.statements if row.verdict)
    return faithfulness_ratio(faithful, len(nli.statements))


async def score_factual_correctness(engine: EvalJudgeEngine, response: str, reference: str) -> float:
    claims_out = await engine.structured_generate(claim_decomposition_prompt(response), ClaimDecompositionOutput)
    if not claims_out.claims:
        return 0.0

    response_verified = await _verify_claims_against_context(engine, claims_out.claims, reference)
    tp = int(sum(response_verified))
    fp = int(sum(not v for v in response_verified))

    ref_claims = await engine.structured_generate(claim_decomposition_prompt(reference), ClaimDecompositionOutput)
    reference_verified = await _verify_claims_against_context(engine, ref_claims.claims or [], response)
    fn = int(sum(not v for v in reference_verified))

    return factual_f1_score(tp, fp, fn)


async def _verify_claims_against_context(engine: EvalJudgeEngine, claims: list[str], context: str) -> list[bool]:
    if not claims:
        return []
    nli = await engine.structured_generate(nli_batch_prompt(context, claims), NLIStatementOutput)
    if not nli.statements:
        return [False] * len(claims)
    return [bool(row.verdict) for row in nli.statements]


__all__ = [
    "score_context_precision",
    "score_context_recall",
    "score_context_relevance",
    "score_factual_correctness",
    "score_faithfulness",
]