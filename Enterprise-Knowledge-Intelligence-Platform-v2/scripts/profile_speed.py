"""Measure where the time goes on YOUR machine: model loading, each upload stage, and each part of an answer.

    python scripts/profile_speed.py --pdf "C:\\path\\to\\ml_notes.pdf" --question "What is a decision tree?"

Options: --question can be repeated; --no-llm skips the answer part (no Ollama needed).
It uses a temporary index, so the documents in the app are not touched. Paste the output back to
get advice based on real numbers.
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import get_settings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Profile upload and answer speed")
    ap.add_argument("--pdf", type=Path, required=True, action="append", help="PDF to upload (repeatable)")
    ap.add_argument("--question", action="append", help="question to ask (repeatable)")
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    import torch
    from embeddings.models import CrossEncoderReranker, STEmbedder
    from services.pipeline import Service, _set_torch_threads

    with tempfile.TemporaryDirectory() as tmp:
        s = get_settings().model_copy(update={"data_dir": Path(tmp), "preload_samples": False})
        _set_torch_threads(s.torch_threads)
        print(f"Machine: {platform.processor() or platform.machine()} · {os.cpu_count()} logical CPUs · "
              f"torch threads {torch.get_num_threads()} · Python {platform.python_version()}")
        print(f"Models: embed={s.embed_model} rerank={s.rerank_model} llm={s.ollama_model} · chunk_words={s.chunk_words}")

        t = time.perf_counter(); emb = STEmbedder(s.embed_model, s.embed_query_prefix); t_emb = time.perf_counter() - t
        t = time.perf_counter(); rr = CrossEncoderReranker(s.rerank_model, s.rerank_max_length); t_rr = time.perf_counter() - t
        print(f"\nLoad embedding model: {t_emb:.1f} s · load reranker: {t_rr:.1f} s")
        svc = Service(s, embedder=emb, reranker=rr, load_llm=not args.no_llm)

        print("\nUPLOAD (each stage in seconds)")
        for pdf in args.pdf:
            mb = pdf.stat().st_size / 1e6
            info = svc.ingest(pdf)
            st = info.stage_seconds
            rate = st["chunks_embedded"] / st["embedding_s"] if st["embedding_s"] else 0
            print(f"  {pdf.name}: {mb:.1f} MB, {info.pages} pages, {st['chunks']} chunks, total {info.ingest_seconds:.1f} s")
            print(f"    tables {st['tables_s']:.1f} (checked {st['table_pages_checked']} pages) · text {st['text_s']:.1f} · "
                  f"page OCR {st['page_ocr_s']:.1f} ({st['scanned_pages']} scanned pages) · chart OCR {st['figure_ocr_s']:.1f} "
                  f"({st['figures']} charts)")
            print(f"    chunking {st['chunking_s']:.2f} · embedding {st['embedding_s']:.1f} ({rate:.1f} chunks/s) · "
                  f"indexing {st['indexing_s']:.2f}")

        if args.no_llm or svc.llm is None:
            return 0
        h = svc.llm.health()
        if not h.get("ok"):
            print(f"\nLLM not ready: {h.get('detail')}")
            return 1
        t = time.perf_counter(); svc.llm.warmup(); print(f"\nLLM warm-up (load {s.ollama_model}): {time.perf_counter() - t:.1f} s")

        print("\nANSWERS (seconds)")
        for q in args.question or ["What is this document about?"]:
            res = svc.engine.answer(q, use_cache=False)
            tm, ls = res["timings"], getattr(svc.llm, "last_stats", {}) or {}
            print(f"  Q: {q}")
            print(f"    retrieval {tm.get('retrieval_ms', 0) / 1000:.2f} · rerank {tm.get('rerank_ms', 0) / 1000:.2f} · "
                  f"first token {tm.get('time_to_first_token_ms', 0) / 1000:.1f} · total {tm.get('total_ms', 0) / 1000:.1f}"
                  + (" · abstained (no LLM call)" if res["abstained"] and not ls else ""))
            if ls:
                print(f"    LLM: model load {ls['model_load_s']} · prompt {ls['prompt_tokens']} tokens in {ls['prompt_s']} s "
                      f"({ls['prompt_tok_per_s']} tok/s) · answer {ls['answer_tokens']} tokens in {ls['answer_s']} s "
                      f"({ls['answer_tok_per_s']} tok/s)")
            svc.llm.last_stats = {}
    return 0


if __name__ == "__main__":
    sys.exit(main())
