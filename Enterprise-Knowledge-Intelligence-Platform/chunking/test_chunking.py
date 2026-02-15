from ingestion.pdf_loader import load_pdf
from chunking.text_chunker import chunk_text

text = load_pdf("data/sample.pdf")
chunks = chunk_text(text)

print(f"Total chunks: {len(chunks)}")
print("\nFirst chunk preview:\n")
print(chunks[0][:500])
