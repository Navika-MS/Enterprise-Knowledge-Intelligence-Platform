"""DocIntel: evidence-grounded Q&A over PDFs.

Run from this folder:   uvicorn main:app --reload
  App:      http://localhost:8000
  Swagger:  http://localhost:8000/docs
"""
from __future__ import annotations

import json
import logging
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pymupdf as fitz  # PyMuPDF
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import BASE_DIR, get_settings
from ingestion import ocr
from services.pipeline import Service
from services.retriever import MODES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
settings = get_settings()
state: dict = {"service": None, "startup": "starting"}


def svc() -> Service:
    if state["service"] is None:
        if state["startup"].startswith("failed"):
            raise HTTPException(503, f"The service could not start: {state['startup'][8:]}")
        raise HTTPException(503, "The service is still starting (loading models). Try again in a few seconds.")
    return state["service"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models and index the sample PDFs in the background so the server answers immediately
    def load():
        try:
            state["startup"] = "loading models"
            service = Service(settings)
            state["service"] = service
            state["startup"] = "indexing sample documents"
            service.preload_samples()
            state["startup"] = "ready"
            log.info("Ready: open http://localhost:8000 (Swagger at /docs)")
            if service.llm is not None:
                service.llm.warmup()
        except Exception as e:
            log.exception("Startup failed")
            state["startup"] = f"failed: {e}"
    threading.Thread(target=load, daemon=True).start()
    yield


app = FastAPI(
    title="DocIntel API",
    version="1.0.0",
    description="Evidence-grounded question answering over enterprise PDFs: hybrid retrieval (BM25 + FAISS), "
                "cross-encoder reranking, citations, abstention, verified calculations and conflict detection. Evaluation is a separate developer tool: `python evaluate.py --mode quick` (see README).",
    lifespan=lifespan,
)


# ------------------------------------------------------------------ status
@app.get("/api/health", tags=["status"], summary="Service status, models and index size")
def health():
    s = state["service"]
    llm = s.llm.health() if s and s.llm else {"ok": False, "detail": "not loaded yet"}
    return {
        "status": state["startup"],
        "documents": len(s.store.docs) if s else 0,
        "chunks": len(s.store.chunks) if s else 0,
        "llm_model": settings.ollama_model,
        "llm": llm,
        "embed_model": settings.embed_model,
        "rerank_model": settings.rerank_model,
        "ocr_available": ocr.available(),
        "abstain_threshold": settings.abstain_threshold,
    }


# ------------------------------------------------------------------ documents
@app.get("/api/documents", tags=["documents"], summary="List indexed documents")
def list_documents():
    return [d.__dict__ for d in svc().store.docs.values()]


@app.post("/api/documents", tags=["documents"], summary="Upload one or more PDFs (indexed in the background)")
async def upload(files: list[UploadFile] = File(...)):
    service = svc()
    jobs = []
    for f in files:
        if not (f.filename or "").lower().endswith(".pdf"):
            raise HTTPException(400, f"{f.filename}: only PDF files are supported")
        tmp = Path(tempfile.mkstemp(suffix=".pdf")[1])
        size = 0
        with tmp.open("wb") as out:
            while chunk := await f.read(1 << 20):
                size += len(chunk)
                if size > settings.max_upload_mb * 1024 * 1024:
                    tmp.unlink(missing_ok=True)
                    raise HTTPException(413, f"{f.filename} is larger than {settings.max_upload_mb} MB")
                out.write(chunk)
        jobs.append(service.start_ingest_job(tmp, Path(f.filename).name))
    return {"jobs": jobs}


@app.get("/api/jobs/{job_id}", tags=["documents"], summary="Progress of an upload/indexing job")
def job(job_id: str):
    j = svc().jobs.get(job_id)
    if not j:
        raise HTTPException(404, "Unknown job")
    return j


@app.delete("/api/documents/{doc_id}", tags=["documents"], summary="Remove a document from the index")
def delete_document(doc_id: str):
    if not svc().delete(doc_id):
        raise HTTPException(404, "Unknown document")
    return {"deleted": doc_id}


@app.get("/api/documents/{doc_id}/file", tags=["documents"], summary="Download/view the original PDF")
def document_file(doc_id: str):
    service = svc()
    path = service.pdf_path(doc_id)
    if doc_id not in service.store.docs or not path.exists():
        raise HTTPException(404, "Unknown document")
    return FileResponse(path, media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="{service.store.docs[doc_id].name}"'})


@app.get("/api/documents/{doc_id}/pages/{page}/image", tags=["documents"],
         summary="Render a page as PNG, optionally highlighting an evidence chunk")
def page_image(doc_id: str, page: int, chunk_id: Optional[str] = None, zoom: float = 1.6):
    service = svc()
    path = service.pdf_path(doc_id)
    if not path.exists():
        raise HTTPException(404, "Unknown document")
    with fitz.open(path) as doc:
        if not 1 <= page <= len(doc):
            raise HTTPException(404, "Page out of range")
        p = doc[page - 1]
        if chunk_id:
            chunk = next((c for c in service.store.chunks if c.id == chunk_id), None)
            if chunk and chunk.bbox:
                r = fitz.Rect(chunk.bbox) + (-4, -4, 4, 4)
                p.draw_rect(r, color=(0.98, 0.62, 0.05), fill=(1, 0.85, 0.2), fill_opacity=0.18, width=2)
        png = p.get_pixmap(matrix=fitz.Matrix(min(zoom, 3), min(zoom, 3))).tobytes("png")
    return Response(png, media_type="image/png")


@app.get("/api/documents/{doc_id}/chunks", tags=["documents"], summary="See the chunks a document was split into")
def document_chunks(doc_id: str, page: Optional[int] = None):
    return [c.to_dict() for c in svc().store.chunks if c.doc_id == doc_id and (page is None or c.page == page)]


# ------------------------------------------------------------------ question answering
class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000, examples=["What is the notice period for a Senior Manager (M2)?"])
    doc_ids: Optional[list[str]] = Field(None, description="Limit the search to these documents")
    use_cache: bool = True


@app.post("/api/ask", tags=["question answering"], summary="Ask a question (full JSON answer)")
def ask(req: AskRequest):
    return svc().engine.answer(req.question, set(req.doc_ids or []) or None, req.use_cache)


@app.post("/api/ask/stream", tags=["question answering"],
          summary="Ask a question (Server-Sent Events: evidence, tokens, final answer)")
def ask_stream(req: AskRequest):
    service = svc()

    def events():
        try:
            for ev in service.engine.answer_stream(req.question, set(req.doc_ids or []) or None, req.use_cache):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as e:
            log.exception("Answer failed")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


class SearchRequest(BaseModel):
    query: str = Field(examples=["hotel cap tier 2"])
    mode: str = Field("hybrid_rerank", description=f"one of {MODES}")
    k: int = 10
    doc_ids: Optional[list[str]] = None


@app.post("/api/search", tags=["question answering"], summary="Retrieval only (no LLM): compare search modes")
def search(req: SearchRequest):
    if req.mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    timings: dict = {}
    res = svc().retriever.search(req.query, min(req.k, 50), req.mode, set(req.doc_ids or []) or None, timings)
    return {"results": [r.to_dict() for r in res], "timings": timings}


# ------------------------------------------------------------------ web page
STATIC = BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")
