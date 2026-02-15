from ingestion.pdf_loader import load_pdf
from chunking.text_chunker import chunk_text


def main():
    pages = load_pdf("data/sample.pdf")
    print("PAGE SAMPLE:")
    print(pages[0])

    chunks = chunk_text(pages)
    print("\nCHUNK SAMPLE:")
    print(chunks[0])


if __name__ == "__main__":
    main()
