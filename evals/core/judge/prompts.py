"""Ragas v2 judge instructions and structured prompts (project-owned)."""

import json
from typing import Any

from pydantic import BaseModel

from .schemas import (
    ClaimDecompositionOutput,
    ContextRecallOutput,
    NLIStatementOutput,
    StatementGeneratorOutput,
)

# --- Decisions (Noul / Choice) instructions ---

CONTEXT_PRECISION_NOUL = (
    "Given the question, answer, and retrieved context excerpt, verify whether the context was "
    "useful in arriving at the given answer. Answer yes only when the context materially helped."
)

CONTEXT_RELEVANCE_JUDGE1_INSTRUCTIONS = (
    "You evaluate whether the Context contains proper information to answer the Question. "
    "Use only the Context and Question — not prior knowledge. "
    "Rate relevance as: none (0 relevant information), partial (some relevant information), "
    "or full (relevant information present)."
)

CONTEXT_RELEVANCE_JUDGE2_INSTRUCTIONS = (
    "Assess how well the Context supports answering the Question using only the Context and Question. "
    "Choose none when no relevant information is present, partial when some is present, "
    "or full when relevant information is present."
)

RELEVANCE_LEVEL_CRITERIA: dict[str, str] = {
    "none": "The context does not contain relevant information to answer the question.",
    "partial": "The context partially contains relevant information to answer the question.",
    "full": "The context contains relevant information to answer the question.",
}

RELEVANCE_LEVEL_TO_RATING: dict[str, int] = {"none": 0, "partial": 1, "full": 2}

NLI_FAITHFULNESS_NOUL = (
    "The statement can be directly inferred from the given context based only on what is written in the context."
)

# --- Structured pipeline instructions (Ragas parity) ---

STATEMENT_GENERATOR_INSTRUCTION = (
    "Given a question and an answer, analyze the complexity of each sentence in the answer. "
    "Break down each sentence into one or more fully understandable statements. "
    "Ensure that no pronouns are used in any statement."
)

NLI_BATCH_INSTRUCTION = (
    "Your task is to judge the faithfulness of a series of statements based on a given context. "
    "For each statement return verdict 1 if the statement can be directly inferred from the context "
    "or 0 if it cannot."
)

CONTEXT_RECALL_INSTRUCTION = (
    "Given a context and an answer, analyze each statement in the answer and classify if the statement "
    "can be attributed to the given context or not. Use only binary classification: 1 if attributable, "
    "0 if not. Provide detailed reasoning for each classification."
)

CLAIM_DECOMPOSITION_INSTRUCTION = (
    "Decompose and break down each of the input sentences into one or more standalone statements. "
    "Each statement should be a standalone claim that can be independently verified. "
    "Follow low atomicity and low coverage: fewer, broader claims."
)


def format_decision_state(
    *,
    question: str | None = None,
    context: str | None = None,
    answer: str | None = None,
    response: str | None = None,
    statement: str | None = None,
) -> str:
    parts: list[str] = []
    if question:
        parts.append(f"Question:\n{question}")
    if context is not None:
        parts.append(f"Context:\n{context}")
    if answer:
        parts.append(f"Answer:\n{answer}")
    if response:
        parts.append(f"Response:\n{response}")
    if statement:
        parts.append(f"Statement:\n{statement}")
    return "\n\n".join(parts)


def build_structured_prompt(
    instruction: str,
    output_model: type[BaseModel],
    input_payload: dict[str, Any],
    *,
    examples: list[tuple[dict[str, Any], BaseModel]] | None = None,
) -> str:
    """Format a Ragas-style structured prompt for chat fallback."""
    output_schema = json.dumps(output_model.model_json_schema())
    examples_str = ""
    if examples:
        blocks = []
        for idx, (example_input, example_output) in enumerate(examples, start=1):
            blocks.append(
                f"Example {idx}\nInput: {json.dumps(example_input, indent=4)}\n"
                f"Output: {example_output.model_dump_json(indent=4)}"
            )
        examples_str = "--------EXAMPLES-----------\n" + "\n\n".join(blocks) + "\n"
    input_json = json.dumps(input_payload, indent=4)
    return (
        f"{instruction}\n"
        "Please return the output in a JSON format that complies with the following schema "
        f"as specified in JSON Schema:\n{output_schema}"
        "Do not use single quotes in your response but double quotes, properly escaped with a backslash.\n\n"
        f"{examples_str}"
        "-----------------------------\n\n"
        f"Now perform the same with the following input\ninput: {input_json}\nOutput: "
    )


def statement_generator_prompt(question: str, answer: str) -> str:
    return build_structured_prompt(
        STATEMENT_GENERATOR_INSTRUCTION,
        StatementGeneratorOutput,
        {"question": question, "answer": answer},
    )


def nli_batch_prompt(context: str, statements: list[str]) -> str:
    return build_structured_prompt(
        NLI_BATCH_INSTRUCTION,
        NLIStatementOutput,
        {"context": context, "statements": statements},
    )


def context_recall_prompt(question: str, context: str, answer: str) -> str:
    return build_structured_prompt(
        CONTEXT_RECALL_INSTRUCTION,
        ContextRecallOutput,
        {"question": question, "context": context, "answer": answer},
    )


def claim_decomposition_prompt(response: str) -> str:
    return build_structured_prompt(
        CLAIM_DECOMPOSITION_INSTRUCTION,
        ClaimDecompositionOutput,
        {"response": response, "atomicity": "low", "coverage": "low"},
    )


def context_precision_state(question: str, context: str, answer: str) -> str:
    return format_decision_state(question=question, context=context, answer=answer)