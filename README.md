# Offline AI PDF Chatbot

Upload PDF files and ask questions about them. Everything runs on your own computer: **no API keys, and no internet needed after setup.**

**Owner:** Hisham Zakaria

## Features

- Upload and search multiple PDFs at once
- Streaming answers, with the file names and page numbers that were searched
- Follow-up questions (the last 3 exchanges are sent to the model)
- Save and reload the search index
- Web interface (Streamlit) and command-line interface
- Clear messages for scanned, password-protected, broken or duplicate PDFs
- Local-only guard: remote Ollama URLs and model names ending in `-cloud` or `:cloud` are rejected

## Tech Stack

| Part | Tool |
|---|---|
| Local LLM and embeddings | Ollama (`llama3.2:3b`, `nomic-embed-text`) |
| Language | Python |
| RAG building blocks | LangChain (`langchain-core`, `langchain-ollama`, `langchain-text-splitters`) |
| Vector search | FAISS (`faiss-cpu`) |
| PDF text extraction | pypdf |
| Web UI | Streamlit |

> This project does not use `langchain-community`, which is no longer maintained. FAISS is called directly, and the index is saved as a FAISS file plus JSON, so no pickle files are loaded.

## How It Works

```
PDFs -> extract text per page -> split into chunks -> Ollama embeddings -> FAISS index
Question -> embed -> find the closest chunks -> local LLM -> answer + sources
```

## Setup (internet needed once)

**Requirements:** Python 3.10 or newer (3.11 or 3.12 recommended) and [Ollama](https://ollama.com/download). 8 GB RAM or more is recommended.

1. Install Ollama and make sure it is running.
2. Download the models:
   ```bash
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```
3. Open a terminal in the project folder and create a virtual environment:
   ```bash
   python -m venv .venv
   ```
   Activate it:
   - Windows (Command Prompt): `.venv\Scripts\activate.bat`
   - Windows (PowerShell): `.venv\Scripts\Activate.ps1`
   - macOS / Linux: `source .venv/bin/activate`
4. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```

You can now disconnect from the internet.

## Run

### Web app

Run this from the project folder, so the local-only Streamlit settings are applied:

```bash
streamlit run app.py
```

Open http://127.0.0.1:8501, upload PDFs, click **Process PDFs**, then ask questions.

### Command line

```bash
python cli.py report.pdf notes.pdf          # index and chat
python cli.py report.pdf --save             # index, save and chat
python cli.py --load                        # chat using the saved index
```

Type `exit` to quit.

## Configuration

Set these environment variables before starting the app.

| Variable | Default | Meaning |
|---|---|---|
| `PDFCHAT_LLM_MODEL` | `llama3.2:3b` | Chat model |
| `PDFCHAT_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `PDFCHAT_OLLAMA_URL` | `http://127.0.0.1:11434` | Local Ollama address |
| `PDFCHAT_CHUNK_SIZE` | `1000` | Characters per chunk |
| `PDFCHAT_CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `PDFCHAT_TOP_K` | `4` | Chunks retrieved per question |
| `PDFCHAT_NUM_CTX` | `8192` | Model context window (tokens); lower it to save memory |
| `PDFCHAT_INDEX_DIR` | `data/index` | Where the index is saved |

Example (macOS / Linux):

```bash
PDFCHAT_LLM_MODEL=your-model-name streamlit run app.py
```

If you change the embedding model, process your PDFs again.

## Project Structure

```
offline-pdf-chatbot/
├── app.py                 # Streamlit web app
├── cli.py                 # Command-line app
├── pdfchat/
│   ├── config.py          # Settings and local-only checks
│   ├── loader.py          # PDF reading and chunking
│   ├── store.py           # FAISS index: build, search, save, load
│   ├── ollama_utils.py    # Ollama clients and health check
│   └── rag.py             # Prompt, retrieval and answering
├── tests/test_core.py     # Tests with fake models
├── .streamlit/config.toml # Local-only server, usage stats off
├── requirements.txt
└── requirements-dev.txt
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests use fake models, so Ollama is not required.

## Troubleshooting

| Problem | Solution |
|---|---|
| "Ollama is not running" | Open the Ollama app, or run `ollama serve` |
| "Model is not installed" | Run the `ollama pull` command shown |
| "No text found" | The PDF is probably scanned. Apply OCR first (for example with OCRmyPDF) |
| Answers are slow | Use a smaller model, or lower `PDFCHAT_TOP_K` |
| Answers miss information | Raise `PDFCHAT_TOP_K`, or ask a more specific question |
| `faiss-cpu` fails to install | Use Python 3.11 or 3.12 in a new virtual environment |

## Privacy

The app reads uploaded PDFs in memory and sends text only to Ollama on your computer. The index is written to disk only when you save it. **A saved index contains the text of your PDFs in plain form**, so protect or delete `data/` as needed. For strict offline use, you can also disable cloud features in Ollama's settings and test with your network turned off.

## Limitations

- No built-in OCR; text inside images is not read.
- Complex tables and multi-column layouts may not extract cleanly.
- Retrieval uses only a few chunks, so whole-document summaries may be incomplete.
- Small local models can make mistakes. Check important answers against the PDF.
- "Sources searched" lists the retrieved pages; it does not prove each one supports the answer.
- Non-English quality depends on the models. The default embedding model works best with English.
- There is one saved index; saving again replaces it.
