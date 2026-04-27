import  os
import tempfile
import streamlit as st
from pypdf import PdfReader
from chain import run_contract_analysis, run_qa

st.set_page_config(
    page_title="ClauseIQ",
    page_icon="⚖️",
    layout="wide",
)

st.markdown("""
<style>
    .risk-high {
        background: #f8d7da;
        border-left: 4px solid #dc3545;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 10px;
    }
    .risk-medium {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 10px;
    }
    .risk-low {
        background: #d4edda;
        border-left: 4px solid #28a745;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 10px;
    }
    .risk-unknown {
        background: #e2e3e5;
        border-left: 4px solid #6c757d;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 10px;
    }
    .clause-title {
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 6px;
    }
    .clause-text {
        font-size: 0.85rem;
        color: #495057;
        margin-bottom: 8px;
        font-style: italic;
    }
    .clause-detail {
        font-size: 0.85rem;
        color: #343a40;
        margin-bottom: 4px;
    }
    .overall-high {
        background: #dc3545;
        color: white;
        padding: 8px 20px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 1.1rem;
    }
    .overall-medium {
        background: #ffc107;
        color: black;
        padding: 8px 20px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 1.1rem;
    }
    .overall-low {
        background: #28a745;
        color: white;
        padding: 8px 20px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 1.1rem;
    }
    .source-box {
        background: #f8f9fa;
        border-left: 3px solid #4361ee;
        padding: 10px 14px;
        border-radius: 4px;
        margin-bottom: 8px;
        font-size: 0.83rem;
    }
</style>
""", unsafe_allow_html=True)


def extract_text_from_pdf(uploaded_file) -> str:
    """Extract all text from uploaded PDF file."""
    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        reader = PdfReader(tmp_path)
        text   = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"

        os.unlink(tmp_path)
        return text.strip()

    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""


def get_risk_color(risk_level: str) -> str:
    colors = {
        "HIGH":    "#dc3545",
        "MEDIUM":  "#ffc107",
        "LOW":     "#28a745",
        "UNKNOWN": "#6c757d",
    }
    return colors.get(risk_level, "#6c757d")


def get_risk_emoji(risk_level: str) -> str:
    emojis = {
        "HIGH":    "🔴",
        "MEDIUM":  "🟡",
        "LOW":     "🟢",
        "UNKNOWN": "⚪",
    }
    return emojis.get(risk_level, "⚪")


def display_overall_risk(analysis: dict):
    """Display the overall risk score at the top."""
    overall  = analysis.get("overall_risk", "UNKNOWN")
    total    = analysis.get("total_clauses", 0)
    high     = analysis.get("high_count", 0)
    medium   = analysis.get("medium_count", 0)
    low      = analysis.get("low_count", 0)
    summary  = analysis.get("summary", "")
    emoji    = get_risk_emoji(overall)

    st.markdown(f"### Overall Contract Risk: {emoji} {overall}")
    st.caption(summary)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Clauses", total)
    col2.metric("High Risk",   high,   delta=None)
    col3.metric("Medium Risk", medium, delta=None)
    col4.metric("Low Risk",    low,    delta=None)
    st.divider()


def display_clause(clause: dict, index: int):
    """Display a single clause with risk analysis."""
    risk_level = clause.get("risk_level", "UNKNOWN")
    css_class  = f"risk-{risk_level.lower()}"
    emoji      = get_risk_emoji(risk_level)
    clause_type = clause.get("type", "Unknown")
    clause_text = clause.get("text", "")
    why_risky   = clause.get("why_risky", "")
    red_flags   = clause.get("red_flags", [])
    safer       = clause.get("safer_alternative", "")
    score       = clause.get("risk_score", 0)

    with st.expander(
        f"{emoji} {clause_type} — {risk_level} Risk  "
        f"(Score: {score}/10)",
        expanded=risk_level == "HIGH"
    ):
        st.markdown(f"""
<div class="{css_class}">
    <div class="clause-title">Clause Text:</div>
    <div class="clause-text">"{clause_text[:300]}..."</div>
    <div class="clause-detail"><strong>Why risky:</strong> {why_risky}</div>
</div>
""", unsafe_allow_html=True)

        if red_flags:
            st.markdown("**Red flags:**")
            for flag in red_flags:
                st.markdown(f"- {flag}")

        if safer:
            st.markdown("**Safer alternative:**")
            st.info(safer)


def display_sources(sources: list):
    """Display source citations for Q&A answers."""
    if not sources:
        return
    with st.expander(f"View {len(sources)} source(s) used"):
        for i, doc in enumerate(sources, 1):
            filename = doc.metadata.get("filename", "Unknown")
            page     = doc.metadata.get("page", "?")
            score    = doc.metadata.get("rerank_score", "N/A")
            excerpt  = doc.page_content.strip()[:300]
            st.markdown(f"""
<div class="source-box">
    <strong>Source {i} — {filename} | Page {page} | Score {score}</strong><br>
    <small>{excerpt}...</small>
</div>
""", unsafe_allow_html=True)


def check_setup():
    """Check API keys are present."""
    if not os.getenv("GROQ_API_KEY"):
        st.error("""
### Groq API Key missing
Add to your `.env` file:
GROQ_API_KEY=your_key_here
        """)
        st.stop()

    if not os.getenv("COHERE_API_KEY"):
        st.error("""
### Cohere API Key missing
Add to your `.env` file:
COHERE_API_KEY=your_key_here
        """)
        st.stop()


def main():
    check_setup()

    # Header
    st.title("⚖️ ClauseIQ")
    st.caption(
        "AI Powered Legal Contract Risk Analyzer — "
        "Upload any contract and get a full risk report instantly"
    )
    st.divider()

    # Sidebar
    with st.sidebar:
        st.header("How ClauseIQ works")
        st.markdown("""
**Step 1 — Upload**
Upload any contract PDF.

**Step 2 — Analysis**
ClauseIQ extracts all clauses
and scores each one:
- 🔴 HIGH risk
- 🟡 MEDIUM risk
- 🟢 LOW risk

**Step 3 — Review**
See exactly why each clause
is risky and get a safer
alternative suggestion.

**Step 4 — Ask questions**
Use the chat below to ask
specific questions about
the contract.

---
**Advanced RAG Pipeline:**
- Query rewriting
- Query expansion
- Query decomposition
- Hybrid search BM25 + Vector
- Cohere reranking
- Context compression
- Context reranking

---
        """)
        st.caption(
            "Built with LangChain + Groq + "
            "ChromaDB + Cohere + Streamlit"
        )

    # Two tabs — Analysis and Q&A
    tab1, tab2 = st.tabs([
        "Contract Analysis",
        "Ask Questions"
    ])

    # ── Tab 1: Contract Analysis ──────────────────────────────
    with tab1:
        st.subheader("Upload a contract for risk analysis")
        st.caption(
            "Supported: NDA, Employment, Vendor, "
            "Service, SaaS agreements"
        )

        uploaded_file = st.file_uploader(
            "Choose a contract PDF",
            type=["pdf"],
            help="Upload any contract PDF to analyze"
        )

        if uploaded_file:
            st.success(f"Uploaded: {uploaded_file.name}")

            if st.button(
                "Analyze Contract",
                type="primary",
                use_container_width=True
            ):
                with st.spinner(
                    "Extracting and analyzing clauses... "
                    "This takes 30-60 seconds..."
                ):
                    # Extract text from PDF
                    contract_text = extract_text_from_pdf(
                        uploaded_file
                    )

                    if not contract_text:
                        st.error("Could not extract text from PDF.")
                        st.stop()

                    # Run analysis
                    analysis = run_contract_analysis(contract_text)

                    # Store in session state
                    st.session_state.analysis      = analysis
                    st.session_state.contract_name = uploaded_file.name

        # Display results if analysis exists
        if "analysis" in st.session_state:
            analysis = st.session_state.analysis
            name     = st.session_state.get(
                "contract_name", "Contract"
            )

            st.subheader(f"Risk Report — {name}")

            # Overall risk
            display_overall_risk(analysis)

            # Sort clauses — HIGH first
            clauses = analysis.get("clauses", [])
            risk_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "UNKNOWN": 3}
            clauses.sort(
                key=lambda x: risk_order.get(
                    x.get("risk_level", "UNKNOWN"), 3
                )
            )

            if clauses:
                st.subheader("Clause by Clause Analysis")
                for i, clause in enumerate(clauses):
                    display_clause(clause, i)
            else:
                st.warning(
                    "No clauses could be extracted "
                    "from this contract."
                )

    # ── Tab 2: Q&A ────────────────────────────────────────────
    with tab2:
        st.subheader("Ask questions about your contracts")
        st.caption(
            "Ask anything about the contracts in your database. "
            "Uses full advanced RAG pipeline."
        )

        # Example questions
        if "messages" not in st.session_state or \
                len(st.session_state.get("messages", [])) == 0:
            st.markdown("#### Try asking:")
            cols = st.columns(2)
            examples = [
                "What are the termination conditions?",
                "Which contract has the strictest NDA?",
                "What are the payment terms across contracts?",
                "Are there any non-compete clauses?",
                "What happens if either party breaches the contract?",
                "Which contract is safest to sign?",
            ]
            for i, question in enumerate(examples):
                col = cols[i % 2]
                if col.button(question, use_container_width=True):
                    st.session_state.setdefault("messages", [])
                    st.session_state["pending"] = question
                    st.rerun()

        st.session_state.setdefault("messages", [])

        # Display chat history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg["role"] == "assistant" and "sources" in msg:
                    display_sources(msg["sources"])

        # Handle question
        query = None
        if "pending" in st.session_state:
            query = st.session_state.pop("pending")
        else:
            query = st.chat_input(
                "Ask a question about your contracts..."
            )

        if query:
            with st.chat_message("user"):
                st.write(query)
            st.session_state.messages.append({
                "role":    "user",
                "content": query,
            })

            with st.chat_message("assistant"):
                with st.spinner(
                    "Running advanced RAG pipeline..."
                ):
                    try:
                        result  = run_qa(query)
                        answer  = result["answer"]
                        sources = result["sources"]
                    except Exception as e:
                        answer  = f"Error: {str(e)}"
                        sources = []

                st.write(answer)
                display_sources(sources)

            st.session_state.messages.append({
                "role":    "assistant",
                "content": answer,
                "sources": sources,
            })


if __name__ == "__main__":
    main()