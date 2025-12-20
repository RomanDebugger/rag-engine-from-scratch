import os
import glob

from src.extract_text import extract_text_from_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.store import VectorStore
from src.rag import RAGAnswerer


# -----------------------------
# 1. Initialize components
# -----------------------------
embedder = Embedder()
vector_store = VectorStore(dim=768)

DOCS_FOLDER = "data/docs/*.pdf"
pdf_files = glob.glob(DOCS_FOLDER)

print(f"Found {len(pdf_files)} PDF files:")
for f in pdf_files:
    print(" -", f)


# -----------------------------
# 2. Ingest each PDF
# -----------------------------
for pdf_path in pdf_files:
    print(f"\nProcessing: {pdf_path}")

    # extract raw text
    text = extract_text_from_pdf(pdf_path)

    # chunk text
    chunks = chunk_text(text, max_chars=500)

    # compute embeddings
    embeddings = embedder.embed(chunks)

    # add to vector store with document ID = filename
    doc_id = os.path.basename(pdf_path)
    vector_store.add(embeddings, chunks, doc_id)

print("\nIngestion complete!\n")


# -----------------------------
# 3. Ask a query
# -----------------------------
query = "What is the problem statement of this project?"
query_embedding = embedder.embed([query])[0]

# retrieve relevant chunks across ALL PDFs
results = vector_store.search(query_embedding, top_k=5)

print("Retrieved chunks:")
for r in results:
    print(f"\n[Document: {r['doc_id']}]")
    print(r["text"])


# -----------------------------
# 4. Ask an LLM for final answer
# -----------------------------
rag = RAGAnswerer(
    api_key=os.getenv("OPENAI_API_KEY"),
    model="gpt-4o-mini"   # Or Groq/TogetherAI if you switch later
)

# gather only the chunk texts
context_chunks = [r["text"] for r in results]

final_answer = rag.answer(
    context_chunks=context_chunks,
    question=query
)

print("\n\n===== FINAL ANSWER =====\n")
print(final_answer)
(final_answer)