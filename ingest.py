"""Build the default vector store from the PDFs in data/.

Usage: uv run python ingest.py
"""
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings

from indexing import EMBEDDING_MODEL, build_index

DATA_DIR = Path("data")
PERSIST_DIRECTORY = "./vectorstore"

if __name__ == "__main__":
    pdfs = sorted(str(p) for p in DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDF found in {DATA_DIR}/")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    db = build_index(pdfs, PERSIST_DIRECTORY, embeddings)
    print(f"Indexed {len(pdfs)} PDF(s), {db._collection.count()} chunks -> {PERSIST_DIRECTORY}")
