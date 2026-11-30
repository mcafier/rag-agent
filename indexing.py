"""PDF loading, cleaning, chunking and index building.

Used by both the CLI (ingest.py) and the app (rag_engine.py), so the
default index and user-uploaded indexes are built the same way.
"""
import re
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def clean_text(text: str) -> str:
    """Rejoin words hyphenated across line breaks ("moth-\\nerboard")."""
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    return text.strip()


def load_chunks(pdf_path: str, source_name: str | None = None) -> list[Document]:
    """Load a PDF and return cleaned chunks with 1-based page numbers."""
    pages = PyPDFLoader(str(pdf_path)).load()
    for page in pages:
        page.page_content = clean_text(page.page_content)
        page.metadata["source"] = source_name or Path(pdf_path).name
        page.metadata["page"] += 1  # PyPDFLoader pages are 0-based

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
    )
    return splitter.split_documents(pages)


def build_index(pdf_paths: list[str], persist_dir: str, embeddings) -> Chroma:
    """Build a persistent index from PDFs, replacing any existing one."""
    chunks = [chunk for path in pdf_paths for chunk in load_chunks(path)]
    if Path(persist_dir).exists():
        shutil.rmtree(persist_dir)
    return Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=str(persist_dir)
    )
