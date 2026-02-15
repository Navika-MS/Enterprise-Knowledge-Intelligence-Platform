import faiss
import numpy as np


class FAISSVectorStore:
    def __init__(self, embedding_dim):
        # Create FAISS index (L2 distance)
        self.index = faiss.IndexFlatL2(embedding_dim)

        # Store metadata for each vector
        self.metadata = []

    # ---------------- ADD DOCUMENTS ---------------- #

    def add_documents(self, embeddings, chunks, document_name="document.pdf"):
        embeddings = np.array(embeddings).astype("float32")
        self.index.add(embeddings)

        for i, chunk in enumerate(chunks):
            metadata_entry = {
                "id": f"chunk_{i}",
                "text": chunk["text"],          # Required for RAG
                "page": chunk.get("page", None),
                "document": document_name
            }
            self.metadata.append(metadata_entry)

    # ---------------- SIMILARITY SEARCH ---------------- #

    def similarity_search(self, query_embedding, top_k=3):
        query_embedding = np.array([query_embedding]).astype("float32")

        distances, indices = self.index.search(query_embedding, top_k)

        results = []

        for i, idx in enumerate(indices[0]):
            if idx < len(self.metadata):
                result = {
                    "id": self.metadata[idx]["id"],
                    "text": self.metadata[idx]["text"],
                    "page": self.metadata[idx]["page"],
                    "document": self.metadata[idx]["document"],
                    "score": float(distances[0][i])
                }
                results.append(result)

        return results
