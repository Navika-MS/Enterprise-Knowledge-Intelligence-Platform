from fastapi import FastAPI
from pydantic import BaseModel

from ingestion.pdf_loader import load_pdf
from chunking.text_chunker import chunk_text
from services.rag_service import RAGService

# Initialize FastAPI app
app = FastAPI(
    title="Enterprise Knowledge Intelligence Platform",
    description="AI-powered platform for enterprise document intelligence",
    version="1.0.0"
)

# --------- LOAD & INDEX DOCUMENTS ON STARTUP ---------

text = load_pdf("data/sample.pdf")
chunks = chunk_text(text)
rag = RAGService(chunks)

# ---------------------------------------------------


class QuestionRequest(BaseModel):
    question: str


@app.get("/health")
def health_check():
    return {"status": "OK"}


@app.post("/ask")
def ask_question(request: QuestionRequest):
    result = rag.ask(request.question)
    return {
        "answer": result["answer"],
        "sources": result["sources"]
    }
