'''
The core of ClauseIQ.

Two jobs:
1. Clause Extraction
   Takes raw contract text and extracts
   individual clauses with their types

2. Risk Scoring
   For each clause:
   - Assigns risk level: HIGH / MEDIUM / LOW
   - Explains why it is risky in simple English
   - Suggests a safer alternative clause
'''
import os
import json
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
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


# ── Technique 1: Clause Extraction ───────────────────────────
EXTRACTION_PROMPT = PromptTemplate(
    input_variables=["contract_text"],
    template="""You are an expert legal analyst.
Extract all important clauses from this contract text.
For each clause identify its type and extract the exact text.

Clause types to look for:
- Liability
- Indemnification
- Termination
- Payment
- Intellectual Property
- Non-Compete
- Confidentiality
- Governing Law
- Dispute Resolution
- Force Majeure
- Auto Renewal
- Warranty
- Limitation of Damages

Return a JSON array. Each item must have:
- "type": clause type from the list above
- "text": exact clause text from the contract
- "location": brief description of where it appears

Return ONLY valid JSON array, no other text.
Example format:
[
  {{
    "type": "Termination",
    "text": "Either party may terminate with 30 days notice.",
    "location": "Section 8.1"
  }}
]

Contract text:
{contract_text}

JSON array of clauses:"""
)


def extract_clauses(contract_text: str, llm) -> list:
    print("\nExtracting clauses...")
    try:
        max_chars = 3000
        text      = contract_text[:max_chars]

        prompt   = EXTRACTION_PROMPT.format(contract_text=text)
        response = llm.invoke(prompt)
        content  = response.content.strip()

        # Clean JSON response
        content = content.replace("```json", "").replace("```", "").strip()
        content = content.replace("\n", " ").strip()

        # Parse JSON with fallback
        try:
            clauses = json.loads(content)
        except json.JSONDecodeError:
            start = content.find("[")
            end   = content.rfind("]") + 1
            if start != -1 and end > start:
                clauses = json.loads(content[start:end])
            else:
                raise

        if isinstance(clauses, list):
            print(f"  Extracted {len(clauses)} clauses.")
            return clauses
        return []

    except Exception as e:
        print(f"  Clause extraction failed: {e}")
        return []


# ── Technique 2: Risk Scoring ────────────────────────────────
RISK_PROMPT = PromptTemplate(
    input_variables=["clause_type", "clause_text"],
    template="""You are an expert legal risk analyst.
Analyze this contract clause and assess its risk level.

Clause Type: {clause_type}
Clause Text: {clause_text}

Provide a risk analysis in this exact JSON format:
{{
  "risk_level": "HIGH" or "MEDIUM" or "LOW",
  "risk_score": number from 1 to 10,
  "why_risky": "explain in 2-3 simple sentences why this is risky",
  "red_flags": ["flag1", "flag2"],
  "safer_alternative": "suggest a safer version of this clause in simple terms"
}}

Risk level guidelines:
- HIGH: Could cause serious financial or legal harm
  Examples: unlimited liability, no termination rights,
  signing away all IP forever, very long non-compete
- MEDIUM: Could cause problems but manageable
  Examples: long notice periods, broad confidentiality,
  automatic renewal, one-sided payment terms
- LOW: Standard and fair clause
  Examples: reasonable notice periods, mutual termination,
  standard governing law clause

Return ONLY valid JSON, no other text.

Risk analysis:"""
)


def score_clause_risk(
    clause: dict,
    llm
) -> dict:
    """
    Scores the risk of a single clause.

    Takes a clause dict with type and text,
    returns the same dict with risk analysis added.
    """
    try:
        prompt   = RISK_PROMPT.format(
            clause_type=clause.get("type", "Unknown"),
            clause_text=clause.get("text", ""),
        )
        response = llm.invoke(prompt)
        content  = response.content.strip()

        # Clean and parse JSON
        content  = content.replace("```json", "").replace("```", "").strip()
        analysis = json.loads(content)

        # Merge clause info with risk analysis
        clause.update(analysis)
        return clause

    except Exception as e:
        print(f"  Risk scoring failed for clause: {e}")
        # Return clause with default low risk if scoring fails
        clause.update({
            "risk_level":       "UNKNOWN",
            "risk_score":       0,
            "why_risky":        "Could not analyze this clause.",
            "red_flags":        [],
            "safer_alternative": "Please consult a legal professional.",
        })
        return clause


def analyze_contract(contract_text: str) -> dict:
    """
    Main function called by chain.py and app.py.

    Takes full contract text and returns:
    - List of all clauses with risk scores
    - Overall contract risk level
    - Summary statistics

    Returns:
    {
        "clauses": [
            {
                "type": "Liability",
                "text": "...",
                "risk_level": "HIGH",
                "risk_score": 9,
                "why_risky": "...",
                "red_flags": ["flag1"],
                "safer_alternative": "..."
            },
            ...
        ],
        "overall_risk": "HIGH",
        "total_clauses": 8,
        "high_count": 3,
        "medium_count": 3,
        "low_count": 2,
        "summary": "This contract has 3 high risk clauses..."
    }
    """
    print("\n" + "=" * 50)
    print("  ClauseIQ — Contract Risk Analysis")
    print("=" * 50)

    llm = get_llm()

    # Step 1 — Extract clauses
    clauses = extract_clauses(contract_text, llm)

    if not clauses:
        return {
            "clauses":      [],
            "overall_risk": "UNKNOWN",
            "total_clauses": 0,
            "high_count":   0,
            "medium_count": 0,
            "low_count":    0,
            "summary":      "Could not extract clauses from this contract.",
        }

    # Step 2 — Score each clause
    print(f"\nScoring risk for {len(clauses)} clauses...")
    scored_clauses = []
    for i, clause in enumerate(clauses, 1):
        print(f"  Scoring clause {i}/{len(clauses)}: {clause.get('type', 'Unknown')}")
        scored = score_clause_risk(clause, llm)
        scored_clauses.append(scored)

    # Step 3 — Calculate overall statistics
    high_count   = sum(1 for c in scored_clauses if c.get("risk_level") == "HIGH")
    medium_count = sum(1 for c in scored_clauses if c.get("risk_level") == "MEDIUM")
    low_count    = sum(1 for c in scored_clauses if c.get("risk_level") == "LOW")
    total        = len(scored_clauses)

    # Overall risk based on high risk clause count
    if high_count >= 3:
        overall_risk = "HIGH"
    elif high_count >= 1 or medium_count >= 3:
        overall_risk = "MEDIUM"
    else:
        overall_risk = "LOW"

    # Step 4 — Generate summary
    summary = (
        f"This contract has {total} clauses analyzed. "
        f"{high_count} are HIGH risk, "
        f"{medium_count} are MEDIUM risk, and "
        f"{low_count} are LOW risk. "
    )

    if overall_risk == "HIGH":
        summary += "Review carefully before signing — significant risks found."
    elif overall_risk == "MEDIUM":
        summary += "Some clauses need attention before signing."
    else:
        summary += "This contract appears relatively standard and fair."

    print(f"\nOverall risk: {overall_risk}")
    print(f"High: {high_count} | Medium: {medium_count} | Low: {low_count}")

    return {
        "clauses":       scored_clauses,
        "overall_risk":  overall_risk,
        "total_clauses": total,
        "high_count":    high_count,
        "medium_count":  medium_count,
        "low_count":     low_count,
        "summary":       summary,
    }


if __name__ == "__main__":
    # Test with a sample contract snippet
    sample_contract = """
    1. LIABILITY
    The Employee shall be personally liable for all damages,
    losses, and costs arising from any breach of this agreement,
    with no limitation on the amount of liability.

    2. NON-COMPETE
    The Employee agrees not to work in any similar industry
    or role for a period of 5 years after termination,
    anywhere in the world.

    3. TERMINATION
    The Company may terminate this agreement at any time
    without notice and without any severance payment.

    4. INTELLECTUAL PROPERTY
    All work created by the Employee during and after
    employment shall be owned exclusively by the Company forever.

    5. PAYMENT
    Payment shall be made within 90 days of invoice submission,
    subject to Company approval at its sole discretion.
    """

    result = analyze_contract(sample_contract)

    print("\nResults:")
    for clause in result["clauses"]:
        print(f"\n  {clause['type']} — {clause['risk_level']}")
        print(f"  Why risky: {clause.get('why_risky', 'N/A')}")
