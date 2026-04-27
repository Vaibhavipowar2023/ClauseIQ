import os
import shutil
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Configuration
PDF_FOLDER = "data/"
CHROMA_DIR = "chroma_db"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 100
EMBED_MODEL =  "sentence-transformers/all-MiniLM-L6-v2"


def check_pdf_exist() :
    if not os.path.exists(PDF_FOLDER) :
        print(f"Folder '{PDF_FOLDER}' does not exist")
        return False

    pdfs = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
    if not pdfs :
        print(f"No PDF files found in '{PDF_FOLDER}'")
        return  False

    print(f"Found {len(pdfs)} contracts : ")
    for pdf in pdfs :
        print(f" {pdf}")
    return True

def load_documents() :
    print("\n Loading contracts.....")
    loader = PyPDFDirectoryLoader(PDF_FOLDER)
    docs = loader.load()
    print(f"Loaded {len(docs)} pages in total.")
    return docs

def split_into_chunks(docs) :
    print("\nSplitting into Clause-level chunks....")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size= CHUNK_SIZE,
        chunk_overlap= CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            "; ",
            ", ",
            " ",
            ""
        ],
    )
    chunks = splitter.split_documents(docs)

    # Add rich metadata to every chunk
    for i, chunk in enumerate(chunks) :
        raw_sources = chunk.metadata.get("source", "unknown")
        filename = os.path.basename(raw_sources)

        chunk.metadata["filename"] = filename
        chunk.metadata["chunk_index"] = i
        chunk.metadata["sources"] = raw_sources
        chunk.metadata["contract"] = filename.replace(".pdf", "")

    print(f"   Created {len(chunks)} clause-level chunks.")
    return  chunks

def create_vectorstore(chunks) :
    if os.path.exists(CHROMA_DIR) :
        print(f" \n Removing old chromadb...")
        shutil.rmtree(CHROMA_DIR)

    print("\n Loading embedding model....")
    embeddings = HuggingFaceEmbeddings(
        model_name =  EMBED_MODEL,
        model_kwargs = {"device" : "cpu"},
        encode_kwargs = {"normalize_embeddings" : True},
    )
    print("Creating Embeddings")

    print("Saving to chromadb This may takes 1-2 minutes.....")
    vectorstore = Chroma.from_documents(
        documents = chunks,
        embedding = embeddings,
        persist_directory= CHROMA_DIR,
    )
    print(f"  Saved {len(chunks)} chunks to ChromaDB")
    return  vectorstore

def main() :
    print("ClauseIQ - contract ingestion")

    if not check_pdf_exist() :
        return
    docs = load_documents()
    chunks = split_into_chunks(docs)
    create_vectorstore(chunks)

    print("Ingestion complete!")

if __name__ == "__main__" :
    main()