"""Terminal interface. Usage: python cli.py file1.pdf file2.pdf"""

import argparse
import sys
from pathlib import Path

from pdfchat.config import Settings
from pdfchat.loader import load_and_split
from pdfchat.ollama_utils import check_ollama, make_embeddings, make_llm
from pdfchat.rag import answer_stream, list_sources
from pdfchat.store import VectorStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat with PDFs offline.")
    parser.add_argument("pdfs", nargs="*", help="PDF files to index")
    parser.add_argument("--save", action="store_true", help="save the new index")
    parser.add_argument("--load", action="store_true", help="use the saved index")
    args = parser.parse_args()
    if bool(args.pdfs) == args.load:
        parser.error("give PDF files, or use --load (not both)")
    if args.save and args.load:
        parser.error("--save only works with PDF files")

    try:
        settings = Settings()
        problems = check_ollama(settings)
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        embeddings = make_embeddings(settings)
        if args.load:
            store = VectorStore.load(settings.index_dir, embeddings, settings.embed_model)
        else:
            files = [(Path(p).name, Path(p).read_bytes()) for p in args.pdfs]
            chunks, warnings = load_and_split(files, settings.chunk_size, settings.chunk_overlap)
            for warning in warnings:
                print(f"Warning: {warning}", file=sys.stderr)
            print(f"Indexing {len(chunks)} chunks...")
            store = VectorStore.build(chunks, embeddings, settings.embed_model)
            if args.save:
                store.save(settings.index_dir)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    llm = make_llm(settings)
    history = []
    print("Ready. Type your question, or 'exit' to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
            if question.lower() in {"exit", "quit"}:
                return 0
            if not question:
                continue
            tokens, docs = answer_stream(question, store, llm, settings.top_k, history)
            print("Bot: ", end="", flush=True)
            answer = ""
            for token in tokens:
                answer += token
                print(token, end="", flush=True)
            print("\nSources searched: " + "; ".join(list_sources(docs)))
            history.append((question, answer))
        except (KeyboardInterrupt, EOFError):
            print()
            return 0
        except Exception as exc:
            print(f"\nError: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
