from dataclasses import dataclass


@dataclass
class RerankSearchConfig:
    """Mutable reranking settings for SearchService."""

    use_hybrid: bool = True
    rerank_enabled: bool = True
    rerank_model: str = ""
    rerank_candidate_multiplier: int = 2
