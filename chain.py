import os
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

from pre_retrieval import process_query
from retrieval import retrieve
from post_retrieval import process_retrieved_docs
from analyzer import analyze_contract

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

# Q&A Prompt
QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a friendly and expert legal contract analyst.
Answer the user's question based strictly on the contract
excerpts provided as context below.

Rules:
1. Answer ONLY from the context provided
2. Write in clear conversational paragraphs
3. Mention which contract and section your answer comes from
4. If the answer is not in the context say:
   I could not find this in the provided contracts.
5. Always end with a practical tip for the user

Context from contracts:
{context}

User Question: {question}

Your Answer:"""
)

def run_contract_analysis(contract_text : str) -> dict:
    """
    Mode 1 — Full contract risk analysis.

    Takes raw contract text and returns complete
    risk report with all clauses scored.

    Called by app.py when user uploads a PDF.
    """
    print("\n Running Contract analysis...")
    return  analyze_contract(contract_text)

def run_qa(question : str) -> dict:
    """
        Mode 2 — Q&A over uploaded contracts.

        Runs the full advanced RAG pipeline:
        Pre-retrieval → Retrieval → Post-retrieval → LLM

        Called by app.py when user types a question
        in the chat interface.

        Returns:
        {
            "answer":   "the answer text",
            "sources":  [list of source documents],
            "queries":  {pre-retrieval query breakdown}
        }
    """
    print(f"\n Running Q&A for : {question}")

    # step 1 - Pre-retrieval
    processed = process_query(question)

    # step 2 - Retrieval
    retrieved = retrieve(processed)

    if not retrieved:
        return {
            "answer":  "I could not find relevant information in the contracts.",
            "sources": [],
            "queries": processed,
        }

    # step 3 - Post- retrieval
    context, final_docs = process_retrieved_docs(question, retrieved)

    # step 4 - Generate answer with LLM
    llm = get_llm()
    prompt = QA_PROMPT.format(
        context = context,
        question = question
    )
    response = llm.invoke(prompt)

    return {
        "answer": response.content.strip(),
        "sources": final_docs,
        "queries": processed,
    }

if __name__ == "__main__":
    # Test Q&A mode
    print("Testing Q&A mode...")
    result = run_qa("What are the termination conditions in the contracts?")

    print("\nAnswer:")
    print(result["answer"])

    print(f"\nSources used: {len(result['sources'])}")
    for doc in result["sources"]:
        filename = doc.metadata.get("filename", "Unknown")
        page     = doc.metadata.get("page", "?")
        score    = doc.metadata.get("rerank_score", "N/A")
        print(f"  {filename} | Page {page} | Score {score}")