from ingestion.pdf_loader import load_pdf
from chunking.text_chunker import chunk_text
from embeddings.embedding_generator import EmbeddingGenerator
from vector_store.faiss_store import FAISSVectorStore

# Load document
text = load_pdf("data/sample.pdf")
chunks = chunk_text(text)

# Generate embeddings
embedder = EmbeddingGenerator()
embeddings = embedder.embed_chunks(chunks)

# Create vector store
store = FAISSVectorStore(embedding_dim=len(embeddings[0]))
store.add_documents(embeddings, chunks)

# Query
query = "What is this document about?"
query_embedding = embedder.embed_chunks([query])[0]

results = store.similarity_search(query_embedding)

print("Top retrieved chunks:\n")
for r in results:
    print(r[:300])
    print("-" * 40)
