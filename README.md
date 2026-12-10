# Seller Strategy RAG Agent

An AI research assistant for Amazon and e-commerce sellers. It answers strategy questions — FBA vs. FBM, trademark registration, Brand Registry, keyword research, platform choice — by retrieving from a curated corpus of 11 industry and USPTO reports, then falling back to live web search for current pricing and news. Every answer comes back with its sources.

![App screenshot](screenshot.png)

## How it works

```
User question
     │
     ▼
LangGraph ReAct agent (GPT-4o-mini)
     │
     ├──► search_corpus ──► Qdrant vector search over 11 seller/USPTO reports
     │
     └──► search_web ─────► Tavily web search (current prices, recent news)
     │
     ▼
Answer with cited sources  ──►  Streamlit chat interface
```

1. **Corpus first.** A system prompt instructs the agent to search the research corpus before anything else. Queries are embedded with OpenAI `text-embedding-3-small` and matched against document chunks stored in Qdrant.
2. **Web fallback.** If the corpus doesn't cover the question, or the question is about current prices or recent news, the agent calls Tavily web search.
3. **Decision-focused answers.** For strategy questions, the agent is prompted to identify the decision context (product type, budget, platform, scale), compare options on cost, competition, logistics, customer fit, and scalability, and end with a recommendation.
4. **Source tracking.** The app reads sources directly from the tool results, not from the model's wording, so the Sources tab reflects what was actually retrieved.

## Features

- Chat interface with clickable example questions
- Sources tab listing every document and web page retrieved, with the questions that used it
- Per-answer display of documents cited and tools used
- Quick stats: total queries, corpus searches, web searches
- Export the chat transcript or the source list as text files

## Research corpus

| Category | Documents |
|---|---|
| USPTO / trademark | USPTO Trademark Registration Toolkit; USPTO Pre-filing Checklist; Trademark Manual of Examining Procedure |
| Amazon Brand Registry & protection | Amazon Brand Registry Application Guide; Amazon Brand Protection Report 2024 |
| Amazon business reports | Amazon Small Business Empowerment Report 2025; State of Amazon Seller Operations 2026 |
| E-commerce strategy | Comparative Study of E-Commerce Platforms; The Ultimate Guide to Amazon Keyword Research; Q4 2025 Retail Media Benchmark Report; Amazon FBA vs FBM: A Strategic Approach |

The source PDFs are not included in this repository.

## Tech stack

- **Agent:** LangGraph (`create_react_agent`), LangChain
- **LLM:** OpenAI GPT-4o-mini
- **Embeddings:** OpenAI `text-embedding-3-small`
- **Vector database:** Qdrant
- **Web search:** Tavily
- **Interface:** Streamlit

## Project structure

```
├── agent.py            # Tools, system prompt, and LangGraph agent
├── streamlit_app.py    # Streamlit chat interface
├── requirements.txt
├── .env.example        # Template for API keys
└── README.md
```

## Running it locally

**1. Clone and install**

```bash
git clone https://github.com/<your-username>/ecommerce-seller-research-agent.git
cd ecommerce-seller-research-agent
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Add API keys**

Copy `.env.example` to `.env` and fill in your keys:

```
OPENAI_API_KEY=
QDRANT_URL=
QDRANT_API_KEY=
TAVILY_API_KEY=
```

Web search is optional; without a Tavily key the agent answers from the corpus only.

**3. Load the corpus**

The agent expects a Qdrant collection named `ecommerce_research`, where each point has:
- a vector from `text-embedding-3-small`
- a payload with `text` (the chunk) and `source` (the PDF filename)

**4. Run**

```bash
streamlit run streamlit_app.py
```

## Example questions

- What are the benefits of FBA vs FBM?
- Compare Amazon and Etsy for handmade products
- What are the steps for Amazon Brand Registry?
- What are current Amazon storage fees?
- How should I optimize product listings for SEO?

## Limitations and next steps

- **No conversation memory.** Each question is answered independently; follow-up questions don't see earlier turns. Next step: pass chat history into the agent.
- **Retrieved vs. cited sources.** The Sources tab lists every document retrieved for a question, which can include chunks the final answer didn't rely on.
- **Evaluation.** Answer quality was checked manually. Next step: a small test set of questions with expected sources to measure retrieval accuracy.

## Author

Michelle — MS in Data Science and Analytics + MBA, Georgia State University
