from ingestion.pdf_loader import load_pdf
from chunking.text_chunker import chunk_text
from services.rag_service import RAGService


def main():
    # Load and process document
    text = load_pdf("data/sample.pdf")
    chunks = chunk_text(text)

    # Initialize RAG system
    rag = RAGService(chunks)

    # Ask question
    question = "What is the purpose of the EY Participant Playbook?"
    answer = rag.ask(question)

    print("\nFINAL ANSWER:\n")
    print(answer)


if __name__ == "__main__":
    main()
