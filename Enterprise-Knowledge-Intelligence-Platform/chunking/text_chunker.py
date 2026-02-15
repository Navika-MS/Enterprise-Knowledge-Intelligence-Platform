def chunk_text(pages, chunk_size=500, overlap=50):
    """
    Splits page-wise text into overlapping chunks
    while preserving page numbers.
    """
    chunks = []

    for page_data in pages:
        page_number = page_data["page"]
        text = page_data["text"]

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            chunks.append({
                "text": chunk_text,
                "page": page_number
            })

            start = end - overlap

    return chunks
