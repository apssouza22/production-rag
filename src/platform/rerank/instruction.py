"""Instruction template validation for predicate-style rerankers."""

DEFAULT_RERANK_INSTRUCTION = "Is this snippet relevant to answer the given query: {document}"

_DEFAULT_FILTER_CUTOFF = 0.5


def validate_rerank_instruction(instruction: str) -> str:
    """Require ``{document}`` and reject unknown format placeholders."""
    if "{document}" not in instruction:
        raise ValueError("instruction must contain the placeholder '{document}'")
    try:
        instruction.format(document="")
    except (KeyError, IndexError) as error:
        raise ValueError(f"instruction contains an unknown placeholder: {error}") from error
    return instruction


def resolve_filter_cutoff(threshold: float | None, configured_threshold: float | None) -> float:
    """Resolve cutoff for filter-style reranking (configured, then call override, then 0.5)."""
    if threshold is not None:
        return threshold
    if configured_threshold is not None:
        return configured_threshold
    return _DEFAULT_FILTER_CUTOFF


def apply_threshold_and_top_n(
    scored: list[tuple[int, float, str]],
    *,
    threshold: float | None,
    top_n: int | None,
) -> list[tuple[int, float, str]]:
    """Sort by score descending, optionally keep score > threshold, then slice top_n."""
    ordered = sorted(scored, key=lambda item: item[1], reverse=True)
    if threshold is not None:
        ordered = [item for item in ordered if item[1] > threshold]
    if top_n is not None:
        ordered = ordered[:top_n]
    return ordered