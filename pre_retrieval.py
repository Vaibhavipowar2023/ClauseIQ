'''
Pre-retrieval - Query optimization Technique.

1. Query Rewriting
   Rewrites vague user questions into precise legal search terms
   "is this contract bad for me?"
   → "liability indemnification unlimited damages risk clauses"

2. Query Expansion
   Expands one query into multiple variations
   "termination clause"
   → ["termination clause", "contract cancellation",
      "notice period", "breach termination rights"]

3. Query Decomposition
   Breaks complex questions into smaller sub-questions
   "what are the risky clauses and overall risk?"
   → ["what liability clauses exist?",
      "what are termination conditions?",
      "what payment terms are mentioned?"]

'''
import  os
import  json
from langchain_groq import  ChatGroq
from langchain.prompts import  PromptTemplate
from dotenv import load_dotenv

load_dotenv()

# configuration
GROQ_MODEL = "llama-3.1-8b-instant"

def get_llm() :
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key :
        raise ValueError(
            "GROQ_API_KEY not found."
            "Add it to your .env file"
        )

    return ChatGroq(
        model = GROQ_MODEL,
        temperature= 0,
        api_key= api_key,
    )

# Technique 1 : Query Rewriting
REWRITE_PROMPT = PromptTemplate(
    input_variables=["query"],
    template="""You are a legal search expert.
Rewrite the user's question into a precise legal search query
that will find the most relevant contract clauses.

Rules:
- Use specific legal terminology
- Focus on the key legal concepts
- Keep it under 15 words
- Return ONLY the rewritten query, nothing else

Original question: {query}

Rewritten legal search query:"""
)

def rewrite_query(query : str, llm) -> str :
    try :
        prompt = REWRITE_PROMPT.format(query = query)
        response = llm.invoke(prompt)
        rewritten = (response.content.strip())
        print(f" Original query :{query}")
        print(f" Rewritten query : {rewritten}")
        return  rewritten
    except Exception as e :
        print(f" Query Rewriting Failed : {e}")
        return query


# Technique 2 : Query Expansion
EXPANSION_PROMPT = PromptTemplate( input_variables=["query"],
    template="""You are a legal search expert.
Generate 4 different search queries that capture the same
legal concept as the original query but using different words.
This helps find all relevant contract clauses.

Rules:
- Each query must be different but related
- Use legal terminology
- Keep each query under 10 words
- Return ONLY a JSON array of 4 strings
- Example format: ["query1", "query2", "query3", "query4"]

Original query: {query}

JSON array of expanded queries:"""
)
def expand_query(query : str, llm) -> list :
    try :
        prompt = EXPANSION_PROMPT.format(query = query)
        response = llm.invoke(prompt)
        content = response.content.strip()

        # clean up response and parse json
        content = content.replace("```json", "").replace("```", "").strip()
        queries = json.loads(content)

        if isinstance(queries, list) and len(queries) > 0 :
            print(f"  Expanded into {len(queries)} queries : ")
            for q in queries :
                print(f"   -{q}")
            return  queries
        return [query]

    except Exception as e :
        print(f"  Query expansion failed : {e}")
        return [query] #fallback to original


# Technique 3 : Query decomposition
DECOMPOSITION_PROMPT = PromptTemplate(
    input_variables=["query"],
    template="""You are a legal expert analyzing contracts.
Break down the user's complex question into 3 simple
sub-questions that together answer the full question.

Rules:
- Each sub-question must be specific and searchable
- Focus on different aspects of the contract
- Keep each sub-question under 12 words
- Return ONLY a JSON array of 3 strings
- Example format: ["sub-question1", "sub-question2", "sub-question3"]

Complex question: {query}

JSON array of sub-questions:"""
)
def decompose_query(query : str, llm) -> list:
    try :
        prompt = DECOMPOSITION_PROMPT.format(query = query)
        response = llm.invoke(prompt)
        content = response.content.strip()

        #cleans and parse json
        content = content.replace("'''json", "").replace("'''","").strip()
        sub_questions = json.loads(content)

        if isinstance(sub_questions , list) and len(sub_questions ) > 0:
            print(f" Decomposed into {len(sub_questions )} sub-questions : ")
            for q in sub_questions :
                print(f"  - {q}")
            return  sub_questions
        return [query]
    except Exception as e :
        print(f"  Query decomposition failed : {e}")
        return [query]



# main function
def process_query(query :str) -> dict :
    print("\n Pre-retrieval processing ")
    print(f" Query : {query}")

    llm = get_llm()

    # step 1 - Rewrite
    print("\n Step 1 : Query Rewriting : ")
    rewritten = rewrite_query(query, llm)

    # step 2 - Expand the rewritten query
    print("\n Step 2 : Query Expansion :")
    expanded = expand_query(rewritten, llm)

    # step 3 : Decompose the original query
    print("\n Step 3 : Query Decomposition : ")
    decomposed = decompose_query(query, llm)

    # combine all queries for retrieval
    all_queries = list(set([rewritten] + expanded + decomposed))

    print(f"\n Total unique queries for retrieval ; {len(all_queries)}")

    return {
        "original":   query,
        "rewritten":  rewritten,
        "expanded":   expanded,
        "decomposed": decomposed,
        "all_queries": all_queries,
    }

if __name__ == "__main__" :
    test_query = "Is this contract dangerous for me to sign?"
    result = process_query(test_query)
    print("\n Final Result")
    print(f" All queries : {result['all_queries']}")