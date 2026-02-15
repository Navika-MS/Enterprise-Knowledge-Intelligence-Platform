from ingestion.pdf_loader import load_pdf
from chunking.text_chunker import chunk_text
from embeddings.embedding_generator import EmbeddingGenerator

text = load_pdf("data/sample.pdf")
chunks = chunk_text(text)

embedder = EmbeddingGenerator()
vectors = embedder.embed_chunks(chunks)

print(f"Total chunks: {len(chunks)}")
print(f"Embedding dimension: {len(vectors[0])}")
