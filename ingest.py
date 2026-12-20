import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from rag_pipeline import get_embeddings

# Load environment variables from .env file
load_dotenv()

DATA_DIR = os.getenv("DATA_DIR", "data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "vectorstore")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 500


def load_pdfs(data_dir: str):
    """Load all PDF files from the data directory page by page."""
    pdf_paths = sorted(Path(data_dir).glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDF files found in '{data_dir}/'. "
            "Please add medical PDFs (e.g., Harrison's, Pharmacology) and try again."
        )

    all_documents = []
    for pdf_path in pdf_paths:
        print(f"Loading: {pdf_path.name} ...")
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        for doc in pages:
            doc.metadata["source"] = pdf_path.name
            doc.metadata["page"] = doc.metadata.get("page", 0) + 1
        all_documents.extend(pages)
        print(f"  -> Loaded {len(pages)} pages from {pdf_path.name}")

    return all_documents


def split_documents(documents):
    """Split medical pages into overlapping chunks to preserve clinical context."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Total text chunks created: {len(chunks)}")
    return chunks


def build_vectorstore(chunks, chroma_dir: str):
    """Embed chunks and persist them to a local ChromaDB vector store in batches."""
    embeddings = get_embeddings()
    vectorstore = Chroma(
        collection_name="healthcare_knowledge",
        embedding_function=embeddings,
        persist_directory=chroma_dir,
    )

    total = len(chunks)
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        batch = chunks[start:end]
        vectorstore.add_documents(batch)
        print(f"Indexed chunks {start + 1} to {end} / {total}")

    print(f"\nVector store successfully saved to '{chroma_dir}/'.")


def main():
    print("=== Healthcare Knowledge Assistant: Document Ingestion ===\n")
    documents = load_pdfs(DATA_DIR)
    chunks = split_documents(documents)
    build_vectorstore(chunks, CHROMA_DIR)


if __name__ == "__main__":
    main()
