class EmbeddingsError(Exception):
    """Base error for embedding operations."""


class EmbeddingsProviderError(EmbeddingsError):
    """Raised when an embeddings provider cannot be constructed."""

    def __init__(self, provider: str, message: str) -> None:
        super().__init__(message)
        self.provider = provider