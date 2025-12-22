import faiss
import numpy as np


class VectorStore:
    def __init__(self, dim=768):
        self.index = faiss.IndexFlatL2(dim)
        self.embeddings = []          
        self.metadata = []            

    def add(self, embeddings, chunks, doc_id):
        embeddings = np.array(embeddings).astype('float32')

        for i, emb in enumerate(embeddings):
            self.embeddings.append(emb)
            self.metadata.append({
                "doc_id": doc_id,
                "chunk_id": i,
                "text": chunks[i]
            })

        self.index.add(embeddings)

    def search(self, query_embedding, top_k=5, doc_filter=None):
        query_embedding = np.array([query_embedding]).astype('float32')

        # Over-fetch candidates (CRITICAL)
        search_k = max(top_k * 5, 20)

        distances, indices = self.index.search(query_embedding, search_k)

        results = []
        for idx in indices[0]:
            if idx == -1:
                continue

            meta = self.metadata[idx]

            if doc_filter is None or meta["doc_id"] == doc_filter:
                results.append(meta)

            if len(results) >= top_k:
                break

        return results
