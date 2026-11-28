"""Structured judge outputs mirroring Ragas v2 metric models."""

from pydantic import BaseModel, Field


class StatementGeneratorOutput(BaseModel):
    statements: list[str] = Field(..., description="Atomic statements from the answer")


class StatementFaithfulnessAnswer(BaseModel):
    statement: str
    reason: str
    verdict: int = Field(..., description="1 if faithful, 0 otherwise")


class NLIStatementOutput(BaseModel):
    statements: list[StatementFaithfulnessAnswer]


class ContextRecallClassification(BaseModel):
    statement: str
    reason: str
    attributed: int = Field(..., description="1 if attributable to context, 0 otherwise")


class ContextRecallOutput(BaseModel):
    classifications: list[ContextRecallClassification]


class ClaimDecompositionOutput(BaseModel):
    claims: list[str]