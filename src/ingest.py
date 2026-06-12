"""
ingest.py
---------
Handles document loading, chunking, embedding generation, and
building/persisting a FAISS vector store.

Usage:
    python src/ingest.py --data_dir data/ --index_dir faiss_index/
"""

import argparse
import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


def load_documents(data_dir: str):
    """Load all PDF and TXT files from a directory."""
    documents = []

    pdf_loader = DirectoryLoader(
        data_dir, glob="**/*.pdf", loader_cls=PyPDFLoader
    )
    documents.extend(pdf_loader.load())

    txt_loader = DirectoryLoader(
        data_dir, glob="**/*.txt", loader_cls=TextLoader
    )
    documents.extend(txt_loader.load())

    print(f"Loaded {len(documents)} raw documents from {data_dir}")
    return documents


def chunk_documents(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    """Split documents into overlapping chunks for better retrieval granularity."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks "
          f"(chunk_size={chunk_size}, overlap={chunk_overlap})")
    return chunks


def build_vector_store(chunks, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Embed chunks and build a FAISS vector store."""
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into a FAISS vector store.")
    parser.add_argument("--data_dir", type=str, default="data/", help="Directory containing PDF/TXT files")
    parser.add_argument("--index_dir", type=str, default="faiss_index/", help="Directory to save the FAISS index")
    parser.add_argument("--chunk_size", type=int, default=1000)
    parser.add_argument("--chunk_overlap", type=int, default=200)
    args = parser.parse_args()

    documents = load_documents(args.data_dir)
    if not documents:
        raise ValueError(f"No PDF or TXT files found in {args.data_dir}")

    chunks = chunk_documents(documents, args.chunk_size, args.chunk_overlap)
    vector_store = build_vector_store(chunks)

    os.makedirs(args.index_dir, exist_ok=True)
    vector_store.save_local(args.index_dir)
    print(f"Vector store saved to {args.index_dir}")


if __name__ == "__main__":
    main()
