from src.extract_text import extract_text_from_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.search import SemanticSearchIndex
from src.rag import RAGAnswerer
import os
embedder=Embedder()
text = extract_text_from_pdf("data/PA_report.pdf")
chunks = chunk_text(text, max_chars=500)
embeddings = embedder.embed(chunks)
embeddings = embedder.embed(chunks)

index = SemanticSearchIndex()
index.add_embeddings(embeddings)

# Embed a query
query = "What is the problem statement of this project?"
query_embedding = embedder.embed([query])[0]

# Search
distances, indices = index.search(query_embedding, top_k=3)

top_chunks = [chunks[i] for i in indices]

rag = RAGAnswerer(
    api_key=os.getenv("OPENAI_API_KEY"),
    model="gpt-4o-mini"
)

final_answer = rag.answer(
    context_chunks=top_chunks,
    question=query
)

print("\nFINAL ANSWER:\n")
print(final_answer)