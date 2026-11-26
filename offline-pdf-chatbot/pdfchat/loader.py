"""Read PDFs and split them into chunks that remember file name and page."""

import hashlib
import io
from typing import Iterable, List, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


class PDFError(Exception):
    """A PDF could not be read or contains no extractable text."""


def load_pdf(name: str, data: bytes) -> List[Document]:
    """Return one Document per page that has text."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PDFError(f"{name}: password protected. Remove the password and try again.")
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(Document(page_content=text, metadata={"source": name, "page": number}))
    except PDFError:
        raise
    except Exception as exc:
        raise PDFError(f"{name}: could not read this PDF ({exc}).") from exc

    if not pages:
        raise PDFError(f"{name}: no text found. It may be a scanned PDF; run OCR on it first.")
    return pages


def load_and_split(
    files: Iterable[Tuple[str, bytes]], chunk_size: int, chunk_overlap: int
) -> Tuple[List[Document], List[str]]:
    """Turn (name, bytes) pairs into chunks. Returns (chunks, warnings)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: List[Document] = []
    warnings: List[str] = []
    seen = set()
    for name, data in files:
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            warnings.append(f"{name}: skipped, same content as another file.")
            continue
        seen.add(digest)
        try:
            chunks.extend(splitter.split_documents(load_pdf(name, data)))
        except PDFError as exc:
            warnings.append(str(exc))
    return chunks, warnings
