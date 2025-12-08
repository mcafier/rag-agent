import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Setup
# We use a standard embedding model from HuggingFace. 
# It runs locally (free) and is very efficient.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
PERSIST_DIRECTORY = "./vectorstore" # Where to save the DB on disk

def ingest_document(file_path):
    print(f"--- Loading {file_path} ---")
    loader = PyPDFLoader(file_path)
    raw_documents = loader.load()
    
    # 2. Split
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(raw_documents)
    print(f"--- Split into {len(chunks)} chunks ---")

    # 3. Embed & Store
    # This automatically downloads the model, embeds chunks, and saves to disk
    print("--- Creating Vector Store ---")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    
    # Check if vectorstore already exists to avoid re-indexing if possible, 
    # but for this script we will overwrite/create new for simplicity.
    if os.path.exists(PERSIST_DIRECTORY):
        import shutil
        shutil.rmtree(PERSIST_DIRECTORY)

    db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=PERSIST_DIRECTORY
    )
    print("--- Ingestion Complete. Vector Store Saved. ---")

if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
    
    # I'm using a nice paper on memory as default placeholder
    target_pdf = "data/cpumemory.pdf" 
    
    if os.path.exists(target_pdf):
        ingest_document(target_pdf)
    else:
        print(f"Please place a PDF at {target_pdf} to test ingestion.")