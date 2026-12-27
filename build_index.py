from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).parent
PDF_PATH = BASE_DIR / "data" / "Scheme Detail.pdf"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Add your scheme PDF here first: {PDF_PATH}"
        )

    print("Loading scheme PDF...")
    documents = PyMuPDFLoader(str(PDF_PATH)).load()
    if not documents:
        raise ValueError("No readable text found in the PDF.")

    print(f"Loaded {len(documents)} pages.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")

    print("Creating Hugging Face embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))
    print(f"FAISS index saved in: {VECTORSTORE_DIR}")
    print("The index.pkl file is created automatically by FAISS.")

if __name__ == "__main__":
    main()
