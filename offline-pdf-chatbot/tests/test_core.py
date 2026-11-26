"""Tests that use fake models, so Ollama does not need to be running."""

import io

import pytest
from langchain_core.documents import Document
from reportlab.pdfgen import canvas

from pdfchat.config import Settings
from pdfchat.loader import PDFError, load_and_split, load_pdf
from pdfchat.rag import answer_stream, build_messages, list_sources
from pdfchat.store import VectorStore


class FakeEmbeddings:
    words = ["apple", "rocket", "river"]

    def embed_query(self, text):
        return [float(text.lower().count(w)) + 0.01 for w in self.words]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class FakeLLM:
    def stream(self, messages):
        for part in ("Hello ", "world"):
            yield type("Chunk", (), {"content": part})()


def make_pdf(*pages):
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in pages:
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def make_store():
    docs = [
        Document(page_content=f"All about the {w}.", metadata={"source": "a.pdf", "page": n})
        for n, w in enumerate(FakeEmbeddings.words, start=1)
    ]
    return VectorStore.build(docs, FakeEmbeddings(), "fake")


def test_load_pdf_keeps_page_numbers():
    pages = load_pdf("a.pdf", make_pdf("First page", "", "Third page"))
    assert [p.metadata["page"] for p in pages] == [1, 3]


def test_blank_and_broken_pdfs_raise():
    with pytest.raises(PDFError, match="no text"):
        load_pdf("blank.pdf", make_pdf(""))
    with pytest.raises(PDFError, match="could not read"):
        load_pdf("bad.pdf", b"not a pdf")


def test_bad_and_duplicate_files_give_warnings():
    good = make_pdf("Some text")
    chunks, warnings = load_and_split(
        [("a.pdf", good), ("copy.pdf", good), ("bad.pdf", b"x")], 500, 50
    )
    assert {c.metadata["source"] for c in chunks} == {"a.pdf"}
    assert len(warnings) == 2


def test_search_finds_relevant_chunk():
    assert make_store().search("rocket", k=1)[0].metadata["page"] == 2


def test_save_and_load(tmp_path):
    make_store().save(str(tmp_path))
    loaded = VectorStore.load(str(tmp_path), FakeEmbeddings(), "fake")
    assert loaded.search("river", k=1)[0].metadata["page"] == 3
    with pytest.raises(ValueError, match="built with"):
        VectorStore.load(str(tmp_path), FakeEmbeddings(), "other")


def test_missing_index(tmp_path):
    with pytest.raises(FileNotFoundError):
        VectorStore.load(str(tmp_path), FakeEmbeddings(), "fake")


def test_answer_stream_and_sources():
    tokens, docs = answer_stream("apple", make_store(), FakeLLM(), top_k=2)
    assert "".join(tokens) == "Hello world"
    assert "a.pdf (page 1)" in list_sources(docs)


def test_history_is_limited():
    history = [(f"q{i}", f"a{i}") for i in range(10)]
    assert len(build_messages("new", [], history)) == 8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ollama_url": "http://example.com:11434"},
        {"llm_model": "some-model:120b-cloud"},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"top_k": 0},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)
