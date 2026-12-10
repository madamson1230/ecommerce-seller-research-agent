# Seller Strategy RAG Agent

An AI research assistant for Amazon and e-commerce sellers. It answers strategy questions — FBA vs. FBM, trademark registration, Brand Registry, keyword research, platform choice — by retrieving from a curated corpus of 10 industry and USPTO reports, then falling back to live web search for current pricing and news. Every answer comes back with its sources.

**[Try the live app](https://ecomresearch-hdrjzmvn3xezce2ausbxma.streamlit.app)**

![The app answering a Brand Registry question from the research corpus](screenshot_response.png)

## How it works

```
User question
     │
     ▼
LangGraph ReAct agent (GPT-4o-mini)
     │
     ├──► search_corpus ──► Pinecone vector search over 10 seller/USPTO reports
     │
     └──► search_web ─────► Tavily web search (current prices, recent news)
     │
     ▼
Answer with cited sources  ──►  Streamlit chat interface
```

1. **Corpus first.** A system prompt instructs the agent to search the research corpus before anything else. Queries are embedded with OpenAI `text-embedding-3-small` and matched against document chunks stored in a Pinecone index.
2. **Web fallback.** If the corpus doesn't cover the question, or the question is about current prices or recent news, the agent calls Tavily web search.
3. **Decision-focused answers.** For strategy questions, the agent is prompted to identify the decision context (product type, budget, platform, scale), compare options on cost, competition, logistics, customer fit, and scalability, and end with a recommendation.
4. **Source tracking.** The app reads sources directly from the tool results, not from the model's wording, so the Sources tab reflects what was actually retrieved.

## Features

- Chat interface with clickable example questions
- Sources tab listing every document and web page retrieved, with the questions that used it
- Per-answer display of documents cited and tools used
- Quick stats: total queries, corpus searches, web searches
- Export the chat transcript or the source list as text files

![The Sources tab showing the documents retrieved for a question](screenshot_sources.png)

## Research corpus

| Category | Documents |
|---|---|
| USPTO / trademark | USPTO Trademark Registration Toolkit; USPTO Pre-filing Checklist; U.S. Trademark Law: Rules of Practice & Federal Statutes |
| Amazon Brand Registry & protection | Amazon Brand Registry: Requirements and Enrollment Tips; Amazon Brand Protection Report 2024 |
| Amazon business reports | Amazon Small Business Empowerment Report 2025 |
| E-commerce strategy | Comparative Study of E-Commerce Platforms; The Ultimate Guide to Amazon Keyword Research; Q4 2025 Retail Media Benchmark Report; Amazon FBA vs FBM: A Strategic Approach |

The source PDFs are not included in this repository. The processed corpus is stored privately in Pinecone.

## Tech stack

- **Agent:** LangGraph (`create_react_agent`), LangChain
- **LLM:** OpenAI GPT-4o-mini
- **Embeddings:** OpenAI `text-embedding-3-small`
- **Vector database:** Pinecone (serverless)
- **Ingestion:** pypdf + LangChain text splitter (1,000-character chunks, 200-character overlap)
- **Web search:** Tavily
- **Interface:** Streamlit (deployed on Streamlit Community Cloud)

## Project structure

```
├── agent.py               # Tools, system prompt, and LangGraph agent
├── streamlit_app.py       # Streamlit chat interface
├── ingest.py              # One-time script: chunks and embeds the PDFs, loads them into Pinecone
├── requirements.txt
├── .env.example           # Template for API keys
├── .streamlit/
│   └── config.toml        # App theme
└── README.md
```

## Running it locally

**1. Clone and install**

```bash
git clone https://github.com/madamson1230/ecommerce-seller-research-agent.git
cd ecommerce-seller-research-agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Add API keys**

Copy `.env.example` to `.env` and fill in your keys:

```
OPENAI_API_KEY=
TAVILY_API_KEY=
PINECONE_API_KEY=
```

Web search is optional; without a Tavily key the agent answers from the corpus only.

**3. Load the corpus**

Put your PDFs in a `corpus/` folder (it is gitignored), then run:

```bash
python ingest.py
```

This splits each PDF into chunks, embeds them with `text-embedding-3-small`, and uploads them to a Pinecone index named `ecommerce-research` (created automatically). Each record stores the chunk as `text` and the PDF filename as `source`. Re-running it clears the index and reloads everything.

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

Michelle Adamson — MS in Data Science and Analytics + MBA, Georgia State University. Former Amazon brand manager.
