from embeddings.embedding_generator import EmbeddingGenerator
from vector_store.faiss_store import FAISSVectorStore
import ollama


class RAGService:
    """
    End-to-end Retrieval Augmented Generation (RAG) service
    with citation support and confidence scoring.
    """

    def __init__(self, chunks):
        # Initialize embedding generator
        self.embedder = EmbeddingGenerator()

        # Extract text for embeddings
        texts = [chunk["text"] for chunk in chunks]

        # Generate embeddings
        embeddings = self.embedder.embed_chunks(texts)

        # Initialize FAISS vector store
        self.store = FAISSVectorStore(
            embedding_dim=len(embeddings[0])
        )

        # Add documents with metadata
        self.store.add_documents(
            embeddings,
            chunks,
            document_name="EY_Playbook.pdf"
        )

        # Initialize Ollama client (local LLM)
        self.client = ollama.Client()

    # ---------------- RETRIEVAL ---------------- #

    def retrieve_context(self, question, top_k=3):
        """
        Retrieve top-k relevant chunks with similarity scores.
        """
        query_embedding = self.embedder.embed_chunks([question])[0]
        results = self.store.similarity_search(query_embedding, top_k)
        return results

    # ---------------- GENERATION ---------------- #

    def generate_answer(self, question, retrieved_chunks):
        """
        Generate answer using retrieved context.
        Returns answer + citations + confidence score.
        """

        # Extract context text
        context_texts = [item["text"] for item in retrieved_chunks]
        context = "\n\n".join(context_texts)

        # Prepare citation metadata
        sources = [
            {
                "chunk_id": item["id"],
                "page": item["page"],
                "document": item["document"]
            }
            for item in retrieved_chunks
        ]

        # Strict prompt to reduce hallucination
        prompt = f"""
You are an enterprise AI assistant.

Provide a concise and direct answer in 2–3 sentences.
Use ONLY the information provided in the context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}
"""

        response = self.client.generate(
            model="phi",
            prompt=prompt,
            options={
        "temperature": 0.1,
        "num_predict": 200   # limit output tokens
    }
        )

        answer = response["response"].strip()

        # ---------------- CONFIDENCE SCORING ---------------- #

        scores = [item["score"] for item in retrieved_chunks if "score" in item]

        if scores:
            avg_score = sum(scores) / len(scores)

            # Convert FAISS L2 distance into pseudo confidence (0–1)
            confidence = 1 / (1 + avg_score)
            confidence = round(confidence, 3)
        else:
            confidence = 0.0

        # ---------------------------------------------------- #

        return {
            "answer": answer,
            "confidence": confidence,
            "sources": sources
        }

    # ---------------- FULL PIPELINE ---------------- #

    def ask(self, question):
        """
        Full RAG pipeline:
        retrieve → generate → return answer + confidence + citations
        """
        retrieved_chunks = self.retrieve_context(question)
        return self.generate_answer(question, retrieved_chunks)
