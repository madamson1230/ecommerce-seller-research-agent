"""
Seller Strategy RAG Agent

A LangGraph ReAct agent that answers e-commerce seller questions by:
  1. Retrieving from a curated corpus of industry and USPTO reports (Pinecone vector index)
  2. Falling back to live web search (Tavily) for current pricing and recent news
  3. Returning answers with cited sources
"""

import os

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_openai.embeddings import OpenAIEmbeddings
from langgraph.prebuilt import create_react_agent
from pinecone import Pinecone
from tavily import TavilyClient

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Pinecone index names allow only lowercase letters, numbers and hyphens
INDEX_NAME = os.getenv("PINECONE_INDEX", "ecommerce-research")
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

pinecone_index = Pinecone(api_key=PINECONE_API_KEY).Index(INDEX_NAME)
embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
tavily_client = TavilyClient(api_key=TAVILY_API_KEY) if TAVILY_API_KEY else None

# Readable titles for each document in the research corpus (keys = filenames in corpus/)
DOCUMENT_TITLES = {
    # USPTO / trademark
    "TM-Registration-Toolkit.pdf": "USPTO Trademark Registration Toolkit",
    "TM-Prefiling-Checklist-flyer.pdf": "USPTO Pre-filing Checklist",
    "tmlaw.pdf": "U.S. Trademark Law: Rules of Practice & Federal Statutes (USPTO)",
    # Amazon Brand Registry and protection
    "Requirements and tips for enrolling a brand in Amazon Brand Registry - Sell on Amazon.pdf":
        "Amazon Brand Registry: Requirements and Enrollment Tips",
    "2024 Brand Protection Report - Trustworthy Shopping at Amazon.pdf": "Amazon Brand Protection Report 2024",
    # Amazon business reports
    "small-business-empowerment-report-2025.pdf": "Amazon Small Business Empowerment Report 2025",
    # E-commerce strategy
    "COMPARATIVE STUDY OF E-COMMERCE PLATFORMS.pdf": "Comparative Study of E-Commerce Platforms",
    "The Ultimate Guide to Amazon Keyword Research.pdf": "The Ultimate Guide to Amazon Keyword Research",
    "2025-SMB-Q4_Benchmark_Report.pdf": "Q4 2025 Retail Media Benchmark Report",
    "Amazon FBA vs FBM; a strategic approach to determine which method.pdf":
        "Amazon FBA vs FBM: A Strategic Approach to Determine Which Method",
}


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool
def search_corpus(query: str, top_k: int = 10) -> str:
    """Search e-commerce research documents for established practices, policies, and strategies."""
    try:
        query_vector = embeddings.embed_query(query)
        results = pinecone_index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
        ).matches

        if not results:
            return "No applicable information found in database."

        chunks = []
        for result in results:
            metadata = result.metadata or {}
            text = metadata.get("text", "")
            filename = metadata.get("source", "Unknown Source")
            title = DOCUMENT_TITLES.get(filename, filename)
            # Filename is kept in the tag so the Streamlit app can still extract the .pdf name
            chunks.append(f"[Source: {title} ({filename})]\n{text}\n")

        return "\n\n".join(chunks)

    except Exception as e:
        return f"Error searching research corpus: {e}"


@tool
def search_web(query: str, max_results: int = 5) -> str:
    """Search the web for current industry data and pricing."""
    if tavily_client is None:
        return "Web search is unavailable: TAVILY_API_KEY is not set."

    try:
        response = tavily_client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results,
        )

        if not response.get("results"):
            return "No web results."

        chunks = []
        for result in response["results"]:
            chunks.append(
                f"[Web Source: {result.get('title', 'No title')}]\n"
                f"URL: {result.get('url', '')}\n"
                f"Content: {result.get('content', 'No content available')}\n"
            )

        return "\n\n".join(chunks)

    except Exception as e:
        return f"Error performing web search: {e}"


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
# Sent as the SystemMessage at the start of each conversation in the Streamlit app.
# Without it, the agent often skipped the corpus and went straight to the web.
SYSTEM_PROMPT = (
    "You are a research assistant.\n"
    "Rules:\n"
    "1) For ANY question, FIRST call search_corpus to find information.\n"
    "2) If search_corpus does not have the answer, OR if asked about current prices "
    "or recent news, call search_web.\n"
    "3) Answer in plain paragraphs without numbered lists or bold text.\n"
    "4) When citing sources, put the document source at the end in parentheses.\n"
    "5) Important: Always search before answering.\n\n"
    "Answering guidance:\n"
    "For factual or definition-based questions, provide a clear and direct explanation "
    "based on the retrieved information.\n\n"
    "For strategic or decision-based questions, do not give only a general explanation. "
    "First identify the decision context (such as product type, budget, platform, or scale). "
    "Then compare relevant options using key factors like cost, competition, logistics, "
    "customer fit, and scalability. Clearly explain trade-offs between options and end with "
    "a direct recommendation when appropriate. Keep the answer focused on the decision being "
    "made and prioritize actionable guidance over broad background information."
)

llm = ChatOpenAI(
    model=CHAT_MODEL,
    temperature=0,
    api_key=OPENAI_API_KEY,
    timeout=60,
)

# create_react_agent binds the tools itself, so the model is passed in unbound
graph = create_react_agent(
    model=llm,
    tools=[search_corpus, search_web],
)
