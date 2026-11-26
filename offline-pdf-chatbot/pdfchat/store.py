"""A small FAISS vector store. Saved as a FAISS file plus JSON (no pickle)."""

import json
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np
from langchain_core.documents import Document

BATCH_SIZE = 32


def _prefixes(embed_model: str) -> Tuple[str, str]:
    # nomic-embed-text is trained to expect these task prefixes.
    if "nomic-embed-text" in embed_model:
        return "search_document: ", "search_query: "
    return "", ""


def _normalize(vectors) -> np.ndarray:
    array = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.maximum(norms, 1e-12)


class VectorStore:
    def __init__(self, index, chunks: List[Document], embeddings, embed_model: str):
        self.index = index
        self.chunks = chunks
        self.embeddings = embeddings
        self.embed_model = embed_model

    @classmethod
    def build(cls, chunks: List[Document], embeddings, embed_model: str, progress=None):
        if not chunks:
            raise ValueError("There is no text to index.")
        prefix = _prefixes(embed_model)[0]
        vectors = []
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            vectors.extend(embeddings.embed_documents([prefix + c.page_content for c in batch]))
            if progress:
                progress(min(start + BATCH_SIZE, len(chunks)), len(chunks))
        matrix = _normalize(vectors)
        # Inner product on unit vectors equals cosine similarity.
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        return cls(index, list(chunks), embeddings, embed_model)

    def search(self, query: str, k: int = 4) -> List[Document]:
        prefix = _prefixes(self.embed_model)[1]
        vector = _normalize([self.embeddings.embed_query(prefix + query)])
        _, ids = self.index.search(vector, min(k, len(self.chunks)))
        return [self.chunks[i] for i in ids[0] if i >= 0]

    def save(self, folder: str) -> None:
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        # Writing through Python also works with non-English Windows paths.
        (path / "index.faiss").write_bytes(faiss.serialize_index(self.index).tobytes())
        payload = {
            "embed_model": self.embed_model,
            "chunks": [{"text": c.page_content, "metadata": c.metadata} for c in self.chunks],
        }
        (path / "chunks.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder: str, embeddings, embed_model: str):
        path = Path(folder)
        if not (path / "index.faiss").is_file() or not (path / "chunks.json").is_file():
            raise FileNotFoundError(f"No saved index in '{folder}'.")
        payload = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
        if payload["embed_model"] != embed_model:
            raise ValueError(
                f"This index was built with '{payload['embed_model']}', not '{embed_model}'. "
                "Index the PDFs again."
            )
        raw = np.frombuffer((path / "index.faiss").read_bytes(), dtype="uint8")
        index = faiss.deserialize_index(raw)
        chunks = [Document(page_content=c["text"], metadata=c["metadata"]) for c in payload["chunks"]]
        if index.ntotal != len(chunks):
            raise ValueError("The saved index is damaged. Index the PDFs again.")
        return cls(index, chunks, embeddings, embed_model)
