"""Settings. Every value can be overridden with an environment variable."""

import os
from dataclasses import dataclass, field
from urllib.parse import urlparse

# Never send traces to a hosted service, even if the machine has them enabled.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip() or default


@dataclass(frozen=True)
class Settings:
    llm_model: str = field(default_factory=lambda: _env("PDFCHAT_LLM_MODEL", "llama3.2:3b"))
    embed_model: str = field(default_factory=lambda: _env("PDFCHAT_EMBED_MODEL", "nomic-embed-text"))
    ollama_url: str = field(default_factory=lambda: _env("PDFCHAT_OLLAMA_URL", "http://127.0.0.1:11434"))
    chunk_size: int = field(default_factory=lambda: int(_env("PDFCHAT_CHUNK_SIZE", "1000")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("PDFCHAT_CHUNK_OVERLAP", "150")))
    top_k: int = field(default_factory=lambda: int(_env("PDFCHAT_TOP_K", "4")))
    num_ctx: int = field(default_factory=lambda: int(_env("PDFCHAT_NUM_CTX", "8192")))
    index_dir: str = field(default_factory=lambda: _env("PDFCHAT_INDEX_DIR", "data/index"))

    def __post_init__(self):
        if urlparse(self.ollama_url).hostname not in LOCAL_HOSTS:
            raise ValueError("Offline mode: the Ollama URL must point to this computer.")
        for model in (self.llm_model, self.embed_model):
            if model.endswith(("-cloud", ":cloud")):
                raise ValueError(f"Offline mode: '{model}' is a cloud model. Choose a local one.")
        if self.chunk_size <= 0 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Chunk overlap must be at least 0 and smaller than chunk size.")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
