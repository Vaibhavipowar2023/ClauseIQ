'''
Retrieve data from vector db
'''
import os
from functools import lru_cache # It is a Python decorator that saves the result of a function so it does not run again if called with the same input.
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.schema import  Document
import cohere
from dotenv import  load_dotenv

load_dotenv()

# Configuration
CHROMA_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INITIAL_K = 10
FINAL_K = 5
BM25_WEIGHT = 0.4 # 40% Keyword search
VECTOR_WEIGHT = 0.6 # 60% semantic search

@lru_cache(maxsize= 1)
def get_embeddings() :
    """
    Load embedding model once and cache it.
    lru_cache means this only runs once no matter
    how many times it is called — saves 2-3 seconds.
    """
    print(" Loading embedding model...")
    return  HuggingFaceEmbeddings(
        model_name = EMBED_MODEL,
        model_kwargs = {"device" : "cpu"},
        encode_kwargs = {"normalize_embeddings" : True},
    )

@lru_cache(maxsize= 1)
def get_vectorstore() :
    """
    Load ChromaDB once and cache it.
    Same lru_cache trick — loads only once.
    """
    print(" Loading Chromadb....")
    embeddings = get_embeddings()
    return Chroma(
        persist_directory= CHROMA_DIR,
        embedding_function= embeddings,
    )

def load_all_chunks() -> list :
    """
    Load all chunks from ChromaDB into memory for BM25.
    BM25 needs to see all documents to calculate
    word frequencies across the entire corpus.
    """
    vectorstore = get_vectorstore()
    collections = vectorstore._collection
    results = collections.get(
        include = ["documents" , "metadatas"]
    )
    docs = []
    for text, meta in zip( results["documents"], results["metadatas"]) :
        docs.append(Document(page_content= text, metadata = meta or {}))
    print(f" Loaded {len(docs)} chunks for BM25")
    return docs

def build_hybrid_retriever(all_chunks :list) :
    """
       Build EnsembleRetriever combining BM25 + Vector.

       BM25 catches exact legal terms:
       "indemnification", "force majeure", "liquidated damages"

       Vector search catches meaning:
       "dangerous clause" matching "unlimited liability"

       EnsembleRetriever combines both using
       Reciprocal Rank Fusion (RRF).
    """
    vectorstore = get_vectorstore()

    #BM25 keyword search
    bm25 = BM25Retriever.from_documents(all_chunks)
    bm25.k = INITIAL_K

    # vector = semantic search
    vector = vectorstore.as_retriever(
        search_type = "similarity",
        search_kwargs = {"k" : INITIAL_K}
    )

    # combine both
    hybrid = EnsembleRetriever(
        retrievers= [bm25 , vector],
        weights = [BM25_WEIGHT, VECTOR_WEIGHT],
    )
    return  hybrid

def search_all_queries(queries : list, hybrid_retriever) -> list :
    '''
    Instead of searching once we search 8 times
    and combine all results.
    '''
    all_docs = []
    seen = set()

    for query in queries :
        try :
            docs = hybrid_retriever.invoke(query)
            for doc in docs :
                # Deduplicate by content
                key = doc.page_content[:80]
                if key not in seen :
                    seen.add(key)
                    all_docs.append(doc)
        except Exception as e:
            print(f" Search failed for query '{query}' : {e}")
            continue
    print(f" Found {len(all_docs)} unique chunks across all queries.")
    return all_docs


def rerank_with_cohere(original_query : str, documents : list) -> list :
    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        print("  COHERE_API_KEY not found — skipping reranking.")
        return documents[:FINAL_K]

    if not documents:
        return []

    try:
        co = cohere.Client(api_key)
        docs_text = [doc.page_content for doc in documents]

        print(f"  Reranking {len(docs_text)} chunks...")
        response = co.rerank(
            model="rerank-english-v3.0",
            query=original_query,
            documents=docs_text,
            top_n=FINAL_K,
        )

        # Reorder documents by reranker score
        reranked = []
        for result in response.results:
            doc = documents[result.index]
            doc.metadata["rerank_score"] = round(
                result.relevance_score, 4
            )
            reranked.append(doc)

        print(f"  Reranking done. Top {FINAL_K} chunks selected.")
        return reranked

    except Exception as e:
        print(f"  Reranking failed: {e}")
        return documents[:FINAL_K]

def retrieve(processed_query : dict) -> list :
    """
      Args:
        processed_query: dict from pre_retrieval.process_query()
        {
            "original":    "original user question",
            "all_queries": ["q1", "q2", ... "q8"]
        }

    Returns:
        list of 5 most relevant Document objects
    """
    print("\n Retrieval stage .....")

    original = processed_query["original"]
    all_queries = processed_query["all_queries"]

    print(f" Searching with {len(all_queries)} queries...")

    # build hybrid retriever
    all_chunks = load_all_chunks()
    hybrid_retriever = build_hybrid_retriever(all_chunks)

    # searches with all queries
    candidates = search_all_queries(all_queries, hybrid_retriever)

    # rerank with cohere
    final_docs = rerank_with_cohere(original, candidates)

    return  final_docs

if __name__ == "__main__" :
    from pre_retrieval import process_query

    test_query = "What are the termination conditions?"
    processed = process_query(test_query)
    results = retrieve(processed)

    print(f"\nFinal {len(results)} chunks:")
    for i, doc in enumerate(results, 1):
        filename = doc.metadata.get("filename", "Unknown")
        page = doc.metadata.get("page", "?")
        score = doc.metadata.get("rerank_score", "N/A")
        print(f"\n  [{i}] {filename} | Page {page} | Score {score}")
        print(f"  {doc.page_content[:150]}...")



