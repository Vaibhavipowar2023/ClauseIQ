# ClauseIQ ⚖️

AI Powered Legal Contract Risk Analyzer built with Advanced RAG.

Upload any contract and get a full risk report in seconds —
which clauses are dangerous, why they are risky, and safer alternatives.

---

## What problem does it solve?

Most people sign contracts they don't understand because:
- Hiring a lawyer costs Rs 5000 to Rs 50000 per review
- Contracts are written in complex legal language
- No affordable tool exists for common people

ClauseIQ solves this by analyzing any contract instantly for free.

---

## Features

- Clause extraction — identifies all important clauses
- Risk scoring — HIGH / MEDIUM / LOW for each clause
- Risk explanation — why each clause is dangerous
- Safer alternatives — suggests better clause wording
- Q&A mode — ask questions about any contract
- Cross-contract comparison — compare clauses across multiple contracts

---

## Advanced RAG Pipeline

### Pre-Retrieval
- Query Rewriting — converts vague questions to precise legal terms
- Query Expansion — generates 4 search variations per query
- Query Decomposition — breaks complex questions into sub-questions

### Retrieval
- Hybrid Search — BM25 keyword + Vector semantic search
- Cohere Reranking — scores 70+ candidates, picks best 5

### Post-Retrieval
- Context Compression — removes irrelevant sentences
- Context Reranking — most important chunks go first

---

## Tech Stack

| Component      | Tool                          |
|----------------|-------------------------------|
| LLM            | Llama 3.1 8B via Groq (free)  |
| Embeddings     | all-MiniLM-L6-v2 (local/free) |
| Vector DB      | ChromaDB (local)              |
| Reranker       | Cohere rerank-english-v3.0    |
| Keyword Search | BM25                          |
| Framework      | LangChain                     |
| UI             | Streamlit                     |

---

## Project Structure
ClauseIQ/

├── ingest.py          # PDF loading + clause-level chunking

├── pre_retrieval.py   # Query rewriting + expansion + decomposition

├── retrieval.py       # Hybrid search + Cohere reranking

├── post_retrieval.py  # Context compression + reranking

├── analyzer.py        # Clause extraction + risk scoring

├── chain.py           # Connects all components

├── app.py             # Streamlit UI

├── data/              # Contract PDFs go here

└── pyproject.toml     # Dependencies

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/ClauseIQ.git
cd ClauseIQ
```

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -e .
```

### 4. Add API keys

Create a `.env` file:
GROQ_API_KEY=your_key_here
COHERE_API_KEY=your_key_here

Get free keys from:
- Groq: console.groq.com
- Cohere: dashboard.cohere.com

### 5. Add contract PDFs

Put any contract PDFs inside the `data/` folder.

Supported contracts:
- NDA agreements
- Employment contracts
- Vendor agreements
- SaaS agreements
- Freelance contracts

### 6. Run ingestion

```bash
python ingest.py
```

### 7. Start the app

```bash
streamlit run app.py
```

Open http://localhost:8501

---

## How to use

### Contract Analysis tab
1. Upload any contract PDF
2. Click Analyze Contract
3. See full risk report with colour coded clauses
4. Expand each clause to see why it is risky
5. Get safer alternative suggestions

### Ask Questions tab
Ask anything about your contracts:
- "Which contract has the strictest termination conditions?"
- "What are the payment terms across all contracts?"
- "Are there any non-compete clauses?"
- "What happens if either party breaches the contract?"

---

## API Keys needed

| Key | Where to get | Cost |
|-----|--------------|------|
| GROQ_API_KEY | console.groq.com | Free |
| COHERE_API_KEY | dashboard.cohere.com | Free |
