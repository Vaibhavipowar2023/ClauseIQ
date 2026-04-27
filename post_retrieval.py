'''
Imrove chunks before sending to the llm

1. Context Compression
   Removes irrelevant sentences from each chunk
   keeping only the parts that answer the question

2. Context Reranking
   Reorders compressed chunks by importance
   most relevant chunk goes first because
   LLMs pay more attention to early content
'''
import  os
from langchain_groq import  ChatGroq
from langchain.prompts import PromptTemplate
from langchain.schema import  Document
from dotenv import load_dotenv

load_dotenv()

# Configuration
GROQ_MODEL = "llama-3.1-8b-instant"

def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. "
            "Add it to your .env file."
        )
    return ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
        api_key=api_key,
    )

# Technique 1 : Context Compression

COMPRESSION_PROMPT = PromptTemplate(
    input_variables=["query", "context"],
    template="""You are a legal document analyst.
Extract ONLY the sentences from the context that are
directly relevant to answering the query.
Remove all irrelevant sentences.
Keep the extracted text exactly as it appears — do not rewrite it.
If nothing is relevant return: NOT_RELEVANT

Query: {query}

Context:
{context}

Relevant sentences only:"""
)


def compress_context(query: str, documents: list, llm) -> list:
    print("\nPost-retrieval: Context Compression...")
    compressed_docs = []

    for i, doc in enumerate(documents):
        try:
            prompt   = COMPRESSION_PROMPT.format(
                query=query,
                context=doc.page_content,
            )
            response = llm.invoke(prompt)
            content  = response.content.strip()

            # Skip chunks where nothing is relevant
            if content == "NOT_RELEVANT" or len(content) < 20:
                print(f"  Chunk {i+1}: not relevant — skipped")
                continue

            # Create new document with compressed content
            compressed_doc = Document(
                page_content=content,
                metadata=doc.metadata,
            )
            compressed_docs.append(compressed_doc)
            print(f"  Chunk {i+1}: compressed "
                  f"{len(doc.page_content)} → {len(content)} chars")

        except Exception as e:
            print(f"  Chunk {i+1}: compression failed — {e}")
            compressed_docs.append(doc)
            continue

    # If all chunks were irrelevant use original docs
    if not compressed_docs:
        print("  No relevant chunks after compression — using originals")
        return documents

    print(f"  Kept {len(compressed_docs)} relevant chunks.")
    return compressed_docs

# Technique 2 : Context Reranking

RERANK_PROMPT = PromptTemplate(
    input_variables=["query", "chunks"],
    template="""You are a legal document analyst.
Below are several contract excerpts numbered 1 to {n}.
Rank them from most to least relevant to the query.
Return ONLY a comma separated list of numbers.
Example: 3,1,4,2,5

Query: {query}

Chunks:
{chunks}

Ranking (most to least relevant):"""
)


def rerank_context(
    query: str,
    documents: list,
    llm
) -> list:
    """
    Reorders chunks so the most relevant ones come first.

    Why does order matter?
    LLMs pay more attention to content at the
    beginning of the prompt. If the most relevant
    chunk is at position 5, the LLM might miss it.
    Putting it at position 1 ensures it gets noticed.

    This technique is called "Lost in the Middle" fix —
    named after the research paper that showed LLMs
    ignore content in the middle of long prompts.
    """
    print("\nPost-retrieval: Context Reranking...")

    if len(documents) <= 1:
        return documents

    try:
        # Format chunks for the prompt
        chunks_text = ""
        for i, doc in enumerate(documents, 1):
            filename = doc.metadata.get("filename", "Unknown")
            chunks_text += (
                f"\nChunk {i} [{filename}]:\n"
                f"{doc.page_content[:200]}\n"
            )

        prompt = RERANK_PROMPT.format(
            query=query,
            chunks=chunks_text,
            n=len(documents),
        )

        response = llm.invoke(prompt)
        ranking  = response.content.strip()

        # Parse ranking like "3,1,4,2" into [3,1,4,2]
        indices = [
            int(x.strip()) - 1
            for x in ranking.split(",")
            if x.strip().isdigit()
        ]

        # Reorder documents by ranking
        reranked = []
        seen     = set()
        for idx in indices:
            if 0 <= idx < len(documents) and idx not in seen:
                reranked.append(documents[idx])
                seen.add(idx)

        # Add any missed documents at the end
        for i, doc in enumerate(documents):
            if i not in seen:
                reranked.append(doc)

        print(f"  Reranked {len(reranked)} chunks.")
        print(f"  New order: {ranking}")
        return reranked

    except Exception as e:
        print(f"  Reranking failed: {e} — using original order")
        return documents

# Final context for llm
def format_context(documents: list) -> str:
    parts = []
    for i, doc in enumerate(documents, 1):
        filename = doc.metadata.get("filename", "Unknown")
        page = doc.metadata.get("page", "?")
        rerank_score = doc.metadata.get("rerank_score", "N/A")

        part = (
            f"[Source {i}: {filename} | "
            f"Page {page} | "
            f"Relevance: {rerank_score}]\n"
            f"{doc.page_content}"
        )
        parts.append(part)

    return "\n\n---\n\n".join(parts)

# main function
def process_retrieved_docs( query: str, documents: list) -> tuple:
    '''
    Args:
        query: original user question
        documents: list of docs from retrieval.py

    Returns:
        tuple of (formatted_context_string, processed_docs)
    '''
    print("\nPost-retrieval processing...")

    llm = get_llm()

    # Step 1 - Compress each chunk
    compressed = compress_context(query, documents, llm)

    # Step 2 - Rerank compressed chunks
    reranked = rerank_context(query, compressed, llm)

    # Step 3 - Format into final context string
    context = format_context(reranked)

    return context, reranked

if __name__ == "__main__":
    from pre_retrieval import process_query
    from retrieval import retrieve

    test_query = "What are the termination conditions?"

    processed = process_query(test_query)
    retrieved = retrieve(processed)
    context, docs = process_retrieved_docs(test_query, retrieved)

    print("\nFinal compressed context:")
    print(context[:500])
    print(f"\nTotal chunks after post-retrieval: {len(docs)}")