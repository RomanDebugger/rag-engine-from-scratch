import os
import glob

from src.extract_text import extract_text_from_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.store import VectorStore
from src.rag import RAGAnswerer

def infer_scope(query):
    q = query.lower()

    if "this project" in q or "problem statement" in q:
        return "PA_report.pdf"

    if "resume" in q or "skills" in q or "experience" in q:
        return "AkshatResume.pdf"

    if "cn" in q or "computer networks" in q or "osi" in q:
        return "CN THEORY HANDOUT.pdf"

    return None

embedder = Embedder()
vector_store = VectorStore(dim=768)

DOCS_FOLDER = "data/docs/*.pdf"
pdf_files = glob.glob(DOCS_FOLDER)

print(f"Found {len(pdf_files)} PDF files:")
for f in pdf_files:
    print(" -", f)


for pdf_path in pdf_files:
    print(f"\nProcessing: {pdf_path}")
    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(text, max_chars=500)
    embeddings = embedder.embed(chunks)
    doc_id = os.path.basename(pdf_path)
    vector_store.add(embeddings, chunks, doc_id)

print("\nIngestion complete!\n")
query = "What is the problem statement of this project?"
query_embedding = embedder.embed([query])[0]

scope = infer_scope(query)

print(f"\nInferred scope: {scope if scope else 'GLOBAL'}")

results = vector_store.search(
    query_embedding,
    top_k=5,
    doc_filter=scope
)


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