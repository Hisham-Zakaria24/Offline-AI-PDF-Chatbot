"""Create local Ollama clients and check that Ollama is ready."""

from typing import List

from langchain_ollama import ChatOllama, OllamaEmbeddings
from ollama import Client

from .config import Settings


def make_embeddings(settings: Settings):
    return OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_url)


def make_llm(settings: Settings):
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_url,
        temperature=0.1,
        num_ctx=settings.num_ctx,
    )


def _full_name(model: str) -> str:
    return model if ":" in model else f"{model}:latest"


def check_ollama(settings: Settings) -> List[str]:
    """Return a list of problems. An empty list means everything is ready."""
    try:
        response = Client(host=settings.ollama_url, timeout=10).list()
    except Exception:
        return ["Ollama is not running. Open the Ollama app or run: ollama serve"]
    installed = {_full_name(m.model) for m in response.models}
    return [
        f"Model '{model}' is not installed. Run: ollama pull {model}"
        for model in (settings.llm_model, settings.embed_model)
        if _full_name(model) not in installed
    ]
