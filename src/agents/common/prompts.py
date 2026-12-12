"""Prompts for shared agent capabilities."""

ABSTENTION_JUDGE_PROMPT = """You are an answer quality judge. Given a question, retrieved context, and a generated answer, evaluate whether the answer is fully supported by the context.

Output must use exactly these structured fields (verdict, confidence, reasoning) and no others.
Respond ONLY in JSON format with these fields:
- verdict: "supported" | "partial" | "unsupported"
- confidence: float between 0.0 and 1.0
- reasoning: brief explanation

Question: {question}
Context: {context}
Answer: {answer}"""

ABSTENTION_VERDICT_INSTRUCTIONS = "How well is the generated answer supported by the retrieved context?"

ABSTENTION_VERDICT_CHOICES: dict[str, str] = {
    "supported": "The answer is fully grounded in the retrieved context.",
    "partial": "The answer is only partly supported or mixes supported and unsupported claims.",
    "unsupported": "The answer is not supported by the retrieved context.",
}
