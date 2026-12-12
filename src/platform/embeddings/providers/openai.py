from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from src.config import Settings
from src.platform.llm.chat_model import normalize_model

_DEFAULT_BASE_URL = "https://api.openai.com/v1"


def make_openai_embeddings(settings: Settings) -> Embeddings:
    """Build OpenAI embeddings from application settings."""
    emb = settings.embeddings
    base_url = (settings.openai_base_url or _DEFAULT_BASE_URL).rstrip("/")
    kwargs: dict[str, object] = {
        "model": normalize_model(emb.model),
        "api_key": settings.openai_api_key,
        "base_url": base_url,
        "timeout": float(settings.llm_request_timeout),
    }
    if emb.dimensions > 0:
        kwargs["dimensions"] = emb.dimensions
    return OpenAIEmbeddings(**kwargs)