"""
Build the Pinecone index for the Seller Strategy RAG Agent.

Run this once on your own computer (not on Streamlit Cloud):
  1. Put the PDFs in a folder called corpus/ next to this file
  2. Put OPENAI_API_KEY and PINECONE_API_KEY in your .env file
  3. Run:  python ingest.py

It reads every PDF in corpus/, splits the text into chunks, embeds each chunk
with OpenAI text-embedding-3-small, and uploads the chunks to Pinecone with
two metadata fields: "text" (the chunk) and "source" (the PDF filename).

Running it again is safe: it clears the index first, then reloads everything.
"""

import hashlib
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader

load_dotenv()

CORPUS_DIR = Path(__file__).parent / "corpus"
INDEX_NAME = os.getenv("PINECONE_INDEX", "ecommerce-research")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536  # size of text-embedding-3-small vectors

CHUNK_SIZE = 1000     # characters per chunk
CHUNK_OVERLAP = 200   # characters shared between neighbouring chunks
BATCH_SIZE = 100      # chunks embedded and uploaded per request


def read_pdf(path: Path) -> str:
    """Return all the text in a PDF, page by page."""
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def main() -> None:
    if not os.getenv("PINECONE_API_KEY") or not os.getenv("OPENAI_API_KEY"):
        sys.exit("Missing PINECONE_API_KEY or OPENAI_API_KEY in .env")

    pdfs = sorted(CORPUS_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in {CORPUS_DIR}")

    # 1. Split every PDF into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    records = []
    for pdf in pdfs:
        text = read_pdf(pdf)
        chunks = [c for c in splitter.split_text(text) if c.strip()]
        if not chunks:
            print(f"  WARNING: no text found in {pdf.name} (scanned PDF?) - skipped")
            continue
        print(f"  {pdf.name}: {len(chunks)} chunks")
        for i, chunk in enumerate(chunks):
            # Pinecone IDs must be plain ASCII, so hash the filename instead of using it directly
            doc_id = hashlib.md5(pdf.name.encode()).hexdigest()[:12]
            records.append({"id": f"{doc_id}-{i}", "text": chunk, "source": pdf.name})

    print(f"\nTotal: {len(records)} chunks from {len(pdfs)} PDFs")

    # 2. Create the Pinecone index if it doesn't exist yet
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    if not pc.has_index(INDEX_NAME):
        print(f"Creating Pinecone index '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),  # the free plan's region
        )
    index = pc.Index(INDEX_NAME)

    # 3. Clear out any old chunks so re-running doesn't leave stale data
    if index.describe_index_stats().total_vector_count > 0:
        print("Clearing old chunks from the index...")
        index.delete(delete_all=True)

    # 4. Embed and upload in batches
    embedder = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start:start + BATCH_SIZE]
        vectors = embedder.embed_documents([r["text"] for r in batch])
        index.upsert(vectors=[
            {"id": r["id"], "values": v, "metadata": {"text": r["text"], "source": r["source"]}}
            for r, v in zip(batch, vectors)
        ])
        print(f"  Uploaded {min(start + BATCH_SIZE, len(records))}/{len(records)}")

    print(f"\nDone. Index '{INDEX_NAME}' is ready.")


if __name__ == "__main__":
    main()
