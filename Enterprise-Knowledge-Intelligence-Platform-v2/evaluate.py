"""DocIntel evaluation: a developer tool you run from the VS Code terminal (never from the web app).

    python evaluate.py --mode quick      # small representative subset, deterministic checks, no LLM judge
    python evaluate.py --mode full       # every question, retrieval ablation, LLM-as-judge grounding
    python evaluate.py --pdf "C:\\path\\file.pdf"   # evaluate THAT PDF with questions generated from it

Other options:
    --retrieval-only     skip the LLM (no Ollama needed): P@K, R@K, MRR, NDCG only
    --no-judge           full mode without the LLM judge (grounding is then checked lexically)
    --limit N            only the first N questions of the chosen set
    --dataset PATH       your own labelled questions (same JSON format as data/eval_dataset.json)
    --docs DIR           the PDFs those questions are about (default: data/samples)
    --rebuild-index      re-index the evaluation PDFs even if nothing changed
    --pdf FILE           evaluate one PDF of your choice: questions are generated from it automatically
                         (definitions, facts with numbers, lists, plus off-topic questions it must refuse)
    --questions N        how many answerable questions to generate with --pdf (default 12)

The evaluation uses its own index in data/eval_workspace, so your documents in the app are not touched.
That index is built once and reused: a PDF is only (re)indexed when the file or the ingestion settings change.
Reports: data/eval_results/report_<mode>.md (readable) and <mode>_latest.json (machine-readable).
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

from config import get_settings
from evaluation import runner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate DocIntel retrieval and answer quality")
    ap.add_argument("--mode", choices=("quick", "full"), default="quick")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--docs", type=Path)
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--pdf", type=Path)
    ap.add_argument("--questions", type=int, default=12)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    base = get_settings()
    tag = ""
    if args.pdf:
        pdf = args.pdf.resolve()
        if not pdf.exists() or pdf.suffix.lower() != ".pdf":
            print(f"PDF not found: {pdf}")
            return 2
        from services.pipeline import file_doc_id
        tag = pdf.stem
        settings = base.model_copy(update={
            "data_dir": base.eval_workspace / "by_pdf" / file_doc_id(pdf),   # one small index per PDF, reused
            "eval_dataset": base.eval_results_dir / "generated" / f"{pdf.stem}_questions.json",
            "preload_samples": False})
        pdfs = [pdf]
    else:
        settings = base.model_copy(update={
            "data_dir": base.eval_workspace,
            "eval_dataset": (args.dataset or base.eval_dataset).resolve(),
            "eval_docs_dir": (args.docs or base.eval_docs_dir).resolve(),
            "preload_samples": False,
        })
        if not settings.eval_dataset.exists():
            print(f"Dataset not found: {settings.eval_dataset}")
            return 2
        pdfs = sorted(settings.eval_docs_dir.glob("*.pdf"))
        if not pdfs:
            print(f"No PDFs found in {settings.eval_docs_dir}")
            return 2
    if args.rebuild_index and settings.data_dir.exists():
        shutil.rmtree(settings.data_dir)

    t_all = time.perf_counter()
    source = f"pdf={pdfs[0].name} (generated questions)" if args.pdf else \
        f"dataset={settings.eval_dataset.name} · docs={settings.eval_docs_dir}"
    print(f"DocIntel evaluation · mode={args.mode} · {source}")

    # 1. load the models once (embedder, reranker, Ollama client); reused for every question
    t = time.perf_counter()
    from services.pipeline import Service
    service = Service(settings, load_llm=not args.retrieval_only)
    load_s = time.perf_counter() - t
    print(f"Models loaded in {load_s:.1f} s")

    # 2. make sure the evaluation index matches the PDFs (only new/changed files are processed)
    t = time.perf_counter()
    wanted = {p.name for p in pdfs}
    for info in list(service.store.docs.values()):
        if info.name not in wanted:
            service.delete(info.doc_id)
    for pdf in pdfs:
        before = {d.doc_id: d for d in service.store.docs.values()}
        copied = args.pdf is not None and _copy_from_app(service, base, pdf)
        info = service.ingest(pdf)
        status = ("reused the app's index, no re-embedding" if copied else
                  "reused" if before.get(info.doc_id) is info else f"indexed in {info.ingest_seconds:.1f} s")
        print(f"  {pdf.name}: {info.pages} pages, {info.chunks} chunks ({status})")
    index_s = time.perf_counter() - t

    if args.pdf:
        import json
        from evaluation.autogen import generate
        data = generate(service.store.chunks, pdfs[0].name, max_questions=args.questions)
        settings.eval_dataset.parent.mkdir(parents=True, exist_ok=True)
        settings.eval_dataset.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        n_ans = sum(q["answerable"] for q in data["questions"])
        print(f"Generated {n_ans} questions from the PDF + {len(data['questions']) - n_ans} it cannot answer "
              f"-> {settings.eval_dataset}")
        if n_ans == 0:
            print("Could not find definition, number or list sentences to ask about. Write questions yourself and "
                  "use --dataset (see README).")

    if hasattr(service.llm, "warmup") and not args.retrieval_only:
        t = time.perf_counter()
        service.llm.warmup()     # load the LLM once, before timing the first question
        print(f"LLM warm-up: {time.perf_counter() - t:.1f} s")

    # 3. run
    result = runner.evaluate(service, settings, mode=args.mode, limit=args.limit,
                             answers=not args.retrieval_only, judge=False if args.no_judge else None,
                             progress=print)
    result["meta"]["stage_seconds"] = {"load_models": round(load_s, 1), "prepare_index": round(index_s, 1),
                                       **result["meta"]["stage_seconds"],
                                       "total": round(time.perf_counter() - t_all, 1)}
    if args.pdf:
        result["meta"]["pdf"] = str(pdfs[0])
    report = runner.save(result, base, tag)
    print_summary(result)
    name = f"{args.mode}_{tag}" if tag else args.mode
    print(f"\nReport: {report}\nJSON:   {report.parent / (name + '_latest.json')}")
    return 0


def _copy_from_app(service, base, pdf: Path) -> bool:
    """If the app already indexed this exact PDF with the same settings, copy its chunks and vectors
    instead of embedding again (embedding is the slow part on a laptop CPU)."""
    from dataclasses import replace
    from services.pipeline import file_doc_id
    from vector_store.store import IndexStore
    doc_id = file_doc_id(pdf)
    if doc_id in service.store.docs or not (base.index_dir / "docs.json").exists():
        return False
    app = IndexStore(base.index_dir)
    info = app.docs.get(doc_id)
    if info is None or info.fingerprint != service.fingerprint() or app.embeddings is None:
        return False
    rows = [i for i, c in enumerate(app.chunks) if c.doc_id == doc_id]
    if not rows or app.embeddings.shape[1] != service.embedder.dim:
        return False
    info = replace(info, name=pdf.name)
    chunks = [replace(app.chunks[i], doc_name=pdf.name) for i in rows]
    service.store.add_document(info, chunks, app.embeddings[rows])
    return True


def print_summary(r: dict) -> None:
    m = r["meta"]
    line = "-" * 72
    print(f"\n{line}\nSUMMARY ({m['mode']} mode)\n{line}")
    if m.get("pdf"):
        print(f"PDF: {m['pdf']} (generated questions reuse its wording, so scores are optimistic)")
    print(f"Questions: {m['questions_retrieval']} retrieval, {m['questions_answered']} answered "
          f"(dataset has {m['questions_total']})")
    if m["missing_documents"]:
        print(f"WARNING missing documents, their questions score 0: {', '.join(m['missing_documents'])}")
    print("\nRetrieval (page level)      " + "  ".join(f"{k:>6}" for k in runner.HEADLINE) + "   p50 ms")
    for mode, v in r["retrieval"].items():
        print(f"  {mode:<25} " + "  ".join(f"{v.get(k, 0):6.3f}" for k in runner.HEADLINE)
              + f"   {v.get('latency_ms', {}).get('p50', '-')}")
    g = r.get("generation")
    if g:
        print("\nAnswers")
        for k, v in g["summary"].items():
            print(f"  {k:<26} {v:.3f}" if isinstance(v, float) else f"  {k:<26} {v}")
        print("\nLatency (s)                 mean    p50    p90    p95    max")
        for k, v in g["latency_ms"].items():
            if v.get("n"):
                print(f"  {k:<25} " + " ".join(f"{v[x] / 1000:6.1f}" for x in ("mean", "p50", "p90", "p95", "max")))
    print("\nChecks run:")
    for c in m["checks_run"]:
        print(f"  + {c}")
    if m["checks_skipped"]:
        print("Checks skipped:")
        for k, v in m["checks_skipped"].items():
            print(f"  - {k}: {v}")
    print(f"\nTime per stage (s): {m['stage_seconds']}")
    print(f"\nFailed cases: {len(r['failures'])}")
    for f in r["failures"]:
        print(f"  {f['id']:<5} [{f['category']}] {f['kind']}: {f['detail'][:150]}")


if __name__ == "__main__":
    sys.exit(main())
