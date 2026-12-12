from src.platform.embeddings.factory import make_embeddings_client, make_embeddings_service
from src.platform.embeddings.protocol import EmbeddingsClient

__all__ = ["EmbeddingsClient", "make_embeddings_client", "make_embeddings_service"]