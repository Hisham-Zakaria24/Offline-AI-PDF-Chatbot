"""Web interface. Start with: streamlit run app.py"""

import streamlit as st

from pdfchat.config import Settings
from pdfchat.loader import load_and_split
from pdfchat.ollama_utils import check_ollama, make_embeddings, make_llm
from pdfchat.rag import answer_stream, list_sources
from pdfchat.store import VectorStore


def safe_markdown(text: str) -> str:
    # Stop Markdown images in model output from loading remote URLs.
    return text.replace("![", "[")


def reset_chat() -> None:
    st.session_state.messages = []


def show_sources(sources) -> None:
    if sources:
        with st.expander("Sources searched"):
            for source in sources:
                st.text(source)


st.set_page_config(page_title="Offline PDF Chatbot", page_icon="📄")
st.title("📄 Offline PDF Chatbot")
st.caption("Your PDFs are processed on this computer. No API keys needed. By Hisham Zakaria.")

try:
    settings = Settings()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("store", None)

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

    problems = check_ollama(settings)
    for problem in problems:
        st.error(problem)

    if st.button("Process PDFs", type="primary", disabled=bool(problems) or not uploads):
        try:
            with st.spinner("Reading PDFs..."):
                chunks, warnings = load_and_split(
                    [(f.name, f.getvalue()) for f in uploads],
                    settings.chunk_size,
                    settings.chunk_overlap,
                )
            for warning in warnings:
                st.warning(warning)
            if chunks:
                bar = st.progress(0.0, text="Creating embeddings...")
                st.session_state.store = VectorStore.build(
                    chunks,
                    make_embeddings(settings),
                    settings.embed_model,
                    progress=lambda done, total: bar.progress(done / total, text=f"{done}/{total} chunks"),
                )
                reset_chat()
                st.success(f"Ready: {len(chunks)} chunks indexed.")
        except Exception as exc:
            st.error(f"Processing failed: {exc}")

    left, right = st.columns(2)
    if left.button("Save index", disabled=st.session_state.store is None):
        try:
            st.session_state.store.save(settings.index_dir)
            st.success("Saved.")
        except Exception as exc:
            st.error(f"Save failed: {exc}")
    if right.button("Load index", disabled=bool(problems)):
        try:
            st.session_state.store = VectorStore.load(
                settings.index_dir, make_embeddings(settings), settings.embed_model
            )
            reset_chat()
            st.success("Loaded.")
        except Exception as exc:
            st.error(str(exc))

    st.button("Clear chat", on_click=reset_chat)
    st.caption(f"Chat model: {settings.llm_model}")
    st.caption(f"Embedding model: {settings.embed_model}")

if st.session_state.store is None:
    st.info("Upload PDFs and click **Process PDFs**, or load a saved index.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(safe_markdown(message["content"]))
        show_sources(message.get("sources"))

question = st.chat_input("Ask a question about your PDFs", disabled=st.session_state.store is None)
if question:
    previous = st.session_state.messages
    history = [
        (previous[i]["content"], previous[i + 1]["content"]) for i in range(0, len(previous) - 1, 2)
    ]
    with st.chat_message("user"):
        st.markdown(safe_markdown(question))
    with st.chat_message("assistant"):
        try:
            placeholder = st.empty()
            answer = ""
            with st.spinner("Thinking..."):
                tokens, docs = answer_stream(
                    question, st.session_state.store, make_llm(settings), settings.top_k, history
                )
                for token in tokens:
                    answer += token
                    placeholder.markdown(safe_markdown(answer))
            sources = list_sources(docs)
            show_sources(sources)
            st.session_state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer, "sources": sources},
            ]
        except Exception as exc:
            st.error(f"Could not answer: {exc}")
