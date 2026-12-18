"""Errors raised when configuring or invoking rerank backends."""


class RerankError(Exception):
    """Base error for reranking operations."""


class RerankProviderError(RerankError):
    """The selected rerank provider cannot be constructed or invoked."""

    def __init__(self, provider: str, message: str) -> None:
        self.provider = provider
        super().__init__(f"[{provider}] {message}")