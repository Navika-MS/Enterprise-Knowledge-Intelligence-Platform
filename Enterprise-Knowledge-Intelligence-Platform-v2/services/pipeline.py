"""Wires the components together and runs ingestion jobs in the background."""
from __future__ import annotations

import hashlib
import logging
import shutil
import threading
import time
import traceback
import uuid
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

from config import Settings
from services.answer import AnswerEngine
from services.llm import LLM, LLMError, build_llm
from chunking.chunker import chunk_elements
from ingestion.extract import extract_pdf
from schemas import DocumentInfo
from services.retriever import HybridRetriever
from embeddings.models import CrossEncoderReranker, Embedder, Reranker, STEmbedder
from vector_store.store import IndexStore

log = logging.getLogger(__name__)


def file_doc_id(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def _set_torch_threads(n: int) -> None:
    """Use every physical core for the models (torch sometimes picks fewer on Windows)."""
    try:
        import os
        import torch
        n = n or max(1, (os.cpu_count() or 2) // 2)
        torch.set_num_threads(n)
        log.info("Using %d CPU threads for the models", n)
    except Exception:
        pass


class Service:
    def __init__(self, settings: Settings, embedder: Optional[Embedder] = None,
                 reranker: Optional[Reranker] = None, llm: Optional[LLM] = None, load_llm: bool = True):
        self.s = settings
        settings.docs_dir.mkdir(parents=True, exist_ok=True)
        self.store = IndexStore(settings.index_dir)
        if embedder is None or reranker is None:
            _set_torch_threads(settings.torch_threads)
        self.embedder = embedder or STEmbedder(settings.embed_model, settings.embed_query_prefix)
        self.reranker = reranker or CrossEncoderReranker(settings.rerank_model, settings.rerank_max_length)
        self.llm_error = ""
        if llm is None and load_llm:
            try:
                llm = build_llm(settings)
            except (LLMError, ValueError) as e:
                self.llm_error = str(e)
                log.error("LLM not configured: %s", e)
        self.llm = llm
        self.retriever = HybridRetriever(self.store, self.embedder, self.reranker,
                                         settings.retrieve_k, settings.rerank_k, settings.rrf_k)
        self.engine = AnswerEngine(self.retriever, self.llm, settings)
        self.jobs: dict[str, dict] = {}
        self._ingest_lock = threading.Lock()   # one ingestion at a time keeps RAM predictable
        self._jobs_lock = threading.Lock()

    # ------------------------------------------------------------------ ingestion
    def fingerprint(self) -> str:
        """Settings that change what ingestion produces. Same file + same fingerprint = skip."""
        s = self.s
        key = (f"{s.embed_model}|{s.chunk_words}|{s.chunk_overlap_words}|{s.max_table_rows_per_chunk}|"
               f"{s.table_engine}|{s.ocr_enabled}|{s.figure_ocr}|{s.ocr_min_chars}")
        return hashlib.sha1(key.encode()).hexdigest()[:10]

    def ingest(self, path: Path, display_name: Optional[str] = None, progress=None,
               doc_id: Optional[str] = None) -> DocumentInfo:
        """progress(message, fraction 0..1) is called as the PDF moves through the stages.
        The document only becomes searchable after every stage has succeeded (one atomic add)."""
        t0 = time.perf_counter()
        say = progress or (lambda msg, frac=None: None)
        name = display_name or path.name
        st: dict = {}

        t = time.perf_counter()
        doc_id = doc_id or file_doc_id(path)
        fp = self.fingerprint()
        existing = self.store.docs.get(doc_id)
        if existing and existing.fingerprint == fp:
            say("Already indexed (same file, same settings): nothing to redo", 1.0)
            log.info("Skipped %s: already indexed as %s", name, existing.name)
            return existing
        stored = self.s.docs_dir / f"{doc_id}.pdf"
        if path.resolve() != stored.resolve():
            shutil.copyfile(path, stored)
        st["hash_and_copy_s"] = round(time.perf_counter() - t, 3)

        if self._ingest_lock.locked():
            say("Waiting for the previous PDF to finish", 0.0)
        with self._ingest_lock:
            t_wait = time.perf_counter()
            ex: dict = {}
            elements, pages, warnings = extract_pdf(stored, self.s, say, ex)
            st.update({k: v for k, v in ex.items()})

            say("Splitting into chunks", 0.7)
            t = time.perf_counter()
            chunks = chunk_elements(elements, doc_id, name, self.s)
            st["chunking_s"] = round(time.perf_counter() - t, 3)
            if not chunks:
                raise ValueError("No extractable content found (is the PDF empty or image-only without OCR?)")

            t = time.perf_counter()
            vectors, unique = self._embed(chunks, say)
            st["embedding_s"] = round(time.perf_counter() - t, 3)
            st["chunks"], st["chunks_embedded"] = len(chunks), unique

            say("Adding to the search index", 0.99)
            t = time.perf_counter()
            info = DocumentInfo(doc_id=doc_id, name=name, pages=pages, chunks=len(chunks),
                                content_types=dict(Counter(c.content_type for c in chunks)),
                                warnings=warnings, fingerprint=fp)
            info.ingest_seconds = round(time.perf_counter() - t0, 2)
            info.stage_seconds = st
            self.store.add_document(info, chunks, vectors)
            st["indexing_s"] = round(time.perf_counter() - t, 3)
            st["waited_for_other_upload_s"] = round(t_wait - t0 - st["hash_and_copy_s"], 3)
            info.ingest_seconds = round(time.perf_counter() - t0, 2)
        log.info("Ingested %s: %d pages, %d chunks in %.1fs | extract %.1fs (tables %.1fs, OCR %.1fs, charts %.1fs) "
                 "| chunk %.2fs | embed %.1fs | index %.2fs", name, pages, len(chunks), info.ingest_seconds,
                 st["extract_total_s"], st["tables_s"], st["page_ocr_s"], st["figure_ocr_s"], st["chunking_s"],
                 st["embedding_s"], st["indexing_s"])
        return info

    def _embed(self, chunks, say) -> tuple[np.ndarray, int]:
        """Embed in small batches: shows real progress, and questions on other documents can
        still be answered between batches (the embedder is shared). Identical chunk texts
        (repeated headers, boilerplate) are embedded once."""
        all_texts = [c.embed_text for c in chunks]
        uniq = list(dict.fromkeys(all_texts))
        bs = max(1, self.s.embed_batch_size)
        parts, t0 = [], time.perf_counter()
        for i in range(0, len(uniq), bs):
            done = min(i + bs, len(uniq))
            parts.append(self.embedder.embed_passages(uniq[i:i + bs]))
            rate = done / max(time.perf_counter() - t0, 1e-6)
            left = (len(uniq) - done) / rate
            say(f"Embedding chunks {done}/{len(uniq)}" + (f" (about {left:.0f} s left)" if done < len(uniq) else ""),
                0.72 + 0.26 * done / len(uniq))
        vecs = np.vstack(parts).astype("float32")
        row = {t: i for i, t in enumerate(uniq)}
        return vecs[[row[t] for t in all_texts]], len(uniq)

    def start_ingest_job(self, path: Path, display_name: str) -> str:
        doc_id = file_doc_id(path)
        with self._jobs_lock:
            # same file uploaded twice (double click, retry) while the first is still running: reuse that job
            for j in self.jobs.values():
                if j.get("doc_id") == doc_id and j["status"] in ("queued", "running"):
                    path.unlink(missing_ok=True)
                    return j["id"]
            job_id = uuid.uuid4().hex[:10]
            job = {"id": job_id, "file": display_name, "doc_id": doc_id, "status": "queued", "message": "Queued",
                   "progress": 0.0, "doc": None, "error": None, "skipped": False}
            self.jobs[job_id] = job

        def run():
            job["status"] = "running"
            try:
                def report(msg, frac=None):
                    job["message"] = msg
                    if frac is not None:
                        job["progress"] = round(max(job["progress"], frac), 3)
                before = self.store.docs.get(doc_id)
                info = self.ingest(path, display_name, progress=report, doc_id=doc_id)
                job.update(status="done", message="Ready to ask", progress=1.0, doc=info.__dict__,
                           skipped=info is before)
            except Exception as e:  # report any failure to the UI
                log.error("Ingestion failed: %s\n%s", e, traceback.format_exc())
                job.update(status="error", message="Failed", error=str(e))
            finally:
                path.unlink(missing_ok=True)

        threading.Thread(target=run, daemon=True).start()
        return job_id

    def preload_samples(self) -> None:
        """Index the demo PDFs in data/samples on the very first start only.
        A marker file remembers this, so samples you delete never come back."""
        marker = self.s.index_dir / ".samples_loaded"
        if marker.exists() or not self.s.preload_samples or not self.s.samples_dir.exists():
            return
        if not self.store.docs:
            for pdf in sorted(self.s.samples_dir.glob("*.pdf")):
                try:
                    self.ingest(pdf)
                except Exception as e:
                    log.error("Could not ingest sample %s: %s", pdf.name, e)
        marker.touch()

    def delete(self, doc_id: str) -> bool:
        ok = self.store.remove_document(doc_id)
        (self.s.docs_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
        return ok

    def pdf_path(self, doc_id: str) -> Path:
        return self.s.docs_dir / f"{doc_id}.pdf"
