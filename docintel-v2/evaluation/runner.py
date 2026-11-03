"""Evaluation library: scores retrieval and answers on the labelled question set.

This is a developer tool. It is never started by the web app; run it from the terminal with
`python evaluate.py --mode quick` or `python evaluate.py --mode full` (see evaluate.py).

quick  2 questions per category for retrieval, 1 per category answered by the LLM,
       deterministic checks only (no LLM judge). For routine development.
full   every question, retrieval ablation over 4 search modes, every question answered,
       LLM-as-judge grounding on every answer.
"""
from __future__ import annotations

import json
import logging
import re
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from config import Settings
from services.prompts import trim_for_prompt, word_budget
from services.retriever import MODES
from evaluation.judge import judge_grounding
from evaluation.metrics import (completeness, lexical_grounding, mean_dicts, numerical_accuracy, percentile,
                                retrieval_scores)

log = logging.getLogger(__name__)
HEADLINE = ["P@5", "R@5", "MRR", "NDCG@5", "R@1", "R@10"]
QUICK_RETRIEVAL_PER_CATEGORY = 2
QUICK_ANSWERS_PER_CATEGORY = 1


def load_dataset(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["questions"] if isinstance(data, dict) else data


def per_category(questions: list[dict], n: int) -> list[dict]:
    """The first n questions of every category, in dataset order (a small but representative subset)."""
    seen: dict[str, int] = defaultdict(int)
    out = []
    for q in questions:
        if seen[q["category"]] < n:
            seen[q["category"]] += 1
            out.append(q)
    return out


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def gold_pages(q: dict, chunks) -> set[tuple[str, int]]:
    """Labelled evidence as (document, page). A label is either {"doc", "page"} or {"doc", "contains"}:
    "contains" is a short phrase from the evidence, matched in the index, so the labels keep working
    whatever the page numbering or chunk size."""
    out = set()
    for r in q.get("relevant", []):
        if "page" in r:
            out.add((r["doc"], int(r["page"])))
        elif r.get("contains"):
            phrase = _norm(r["contains"])
            out |= {(c.doc_name, c.page) for c in chunks if c.doc_name == r["doc"] and phrase in _norm(c.text)}
    return out


def _pages(results) -> list[tuple[str, int]]:
    return [(r.chunk.doc_name, r.chunk.page) for r in results]


def _lat(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "mean": round(statistics.fmean(vals), 1), "p50": percentile(vals, 50),
            "p90": percentile(vals, 90), "p95": percentile(vals, 95), "max": round(max(vals), 1)}


def evaluate(service, settings: Settings, mode: str = "full", limit: Optional[int] = None,
             answers: bool = True, judge: Optional[bool] = None,
             progress: Optional[Callable[[str], None]] = None) -> dict:
    """Runs the evaluation and returns a JSON-serialisable result. Nothing here is ingested:
    the caller prepares the index once and it is reused for every question."""
    say = progress or (lambda m: None)
    if mode not in ("quick", "full"):
        raise ValueError("mode must be 'quick' or 'full'")
    all_q = load_dataset(settings.eval_dataset)
    if mode == "quick":
        ret_qs = per_category(all_q, QUICK_RETRIEVAL_PER_CATEGORY)
        ans_qs = per_category(all_q, QUICK_ANSWERS_PER_CATEGORY)
        modes = ("bm25", "dense", "hybrid", "hybrid_rerank")   # the first three take milliseconds
        judge = False if judge is None else judge
    else:
        ret_qs, ans_qs, modes = all_q, all_q, MODES
        judge = settings.judge_enabled if judge is None else judge
    if limit:
        ret_qs, ans_qs = ret_qs[:limit], ans_qs[:limit]

    names = {d.name for d in service.store.docs.values()}
    missing = sorted({r["doc"] for q in ret_qs + ans_qs for r in q.get("relevant", [])} - names)
    checks_run: list[str] = []
    checks_skipped: dict[str, str] = {}
    failures: list[dict] = []
    stage_s: dict[str, float] = {}

    def fail(q, kind, detail):
        failures.append({"id": q["id"], "category": q["category"], "question": q["question"],
                         "kind": kind, "detail": detail})

    # ---------------- retrieval ----------------
    t_stage = time.perf_counter()
    retrieval: dict = {}
    per_q: dict[str, dict] = {q["id"]: {"id": q["id"], "question": q["question"], "category": q["category"],
                                        "answerable": q.get("answerable", True)} for q in ret_qs + ans_qs}
    by_cat_rows: dict[str, list] = defaultdict(list)
    gold = {q["id"]: gold_pages(q, service.store.chunks) for q in ret_qs + ans_qs}
    for q in ret_qs + ans_qs:
        if q.get("relevant") and not gold[q["id"]] and not any(r["doc"] in missing for r in q["relevant"]):
            fail(q, "label_not_found", f"none of the labelled evidence was found in the index: {q['relevant']}")
    answerable = [q for q in ret_qs if q.get("answerable", True) and gold[q["id"]]]
    for m in modes:
        rows, times = [], []
        for i, q in enumerate(answerable, start=1):
            t0 = time.perf_counter()
            try:
                res = service.retriever.search(q["question"], k=10, mode=m)
            except Exception as e:
                fail(q, "error", f"retrieval ({m}) failed: {e}")
                continue
            times.append((time.perf_counter() - t0) * 1000)
            relevant = gold[q["id"]]
            sc = retrieval_scores(_pages(res), relevant)
            rows.append(sc)
            if m == "hybrid_rerank":
                say(f"[{i}/{len(answerable)}] retrieval  R@5={sc['R@5']:.2f} {times[-1]:6.0f} ms  {q['question'][:60]}")
                per_q[q["id"]]["retrieval"] = {k: round(sc[k], 3) for k in ("R@5", "MRR", "NDCG@5")}
                per_q[q["id"]]["retrieved_pages"] = [list(p) for p in _pages(res)[:5]]
                by_cat_rows[q["category"]].append(sc)
                if sc["R@5"] == 0:
                    fail(q, "retrieval_miss", f"no labelled page in the top 5 (expected {sorted(relevant)}, "
                                              f"got {[tuple(p) for p in _pages(res)[:5]]})")
        retrieval[m] = {**mean_dicts(rows), "latency_ms": _lat(times), "n": len(rows)}
    retrieval_by_category = {c: {k: v for k, v in mean_dicts(r).items() if k in HEADLINE} for c, r in by_cat_rows.items()}
    stage_s["retrieval"] = round(time.perf_counter() - t_stage, 1)
    checks_run += [f"retrieval: P@K, R@K, MRR, NDCG over {len(answerable)} questions x {len(modes)} search modes"]

    # ---------------- answers ----------------
    generation, gen_by_cat = None, {}
    llm_ok, llm_reason = service.llm is not None, "no LLM configured"
    if llm_ok and hasattr(service.llm, "health"):
        h = service.llm.health()
        llm_ok, llm_reason = bool(h.get("ok")), h.get("detail", "")
    if not answers:
        checks_skipped["answers"] = "disabled with --retrieval-only"
    elif not llm_ok:
        checks_skipped["answers"] = f"LLM not available ({llm_reason})"
    if answers and llm_ok:
        t_stage, judge_s = time.perf_counter(), 0.0
        rows = []
        for i, q in enumerate(ans_qs, start=1):
            t0 = time.perf_counter()
            try:
                res = service.engine.answer(q["question"], use_cache=False)
            except Exception as e:
                res = {"error": f"{type(e).__name__}: {e}"}
            if res.get("error"):
                per_q[q["id"]]["error"] = res["error"]
                fail(q, "error", res["error"])
                say(f"[{i}/{len(ans_qs)}] answer   ERROR {res['error'][:80]}")
                continue
            answer, abstained = res["answer"], res["abstained"]
            answerable_q = q.get("answerable", True)
            gold_set = gold[q["id"]]
            focus = service.retriever.expand(q["question"])
            ctx_items = [c for c in res.get("evidence", {}).get("items", []) if c.get("in_context")]
            # what the LLM actually read (sources are trimmed before the prompt)
            context_text = "\n\n".join(f"[{c['sid']}] {trim_for_prompt(c['text'], focus, word_budget(focus, settings.prompt_words_per_source))}"
                                       for c in ctx_items)
            row = {"category": q["category"], "answerable": answerable_q, "abstained": abstained,
                   "abstention_correct": float(abstained != answerable_q)}
            cites = res["citations"]
            n_cited = len(cites) + len(res["checks"]["invalid_citations"])
            if answerable_q and not abstained:
                row["citation_validity"] = len(cites) / n_cited if n_cited else 0.0
                row["citation_accuracy"] = (sum((c["doc_name"], c["page"]) in gold_set for c in cites) / len(cites)) if cites else 0.0
                row["citation_coverage"] = res["checks"]["citation_coverage"]
                row["completeness"] = completeness(q.get("key_points", []), answer)
                row["numerical_accuracy"] = numerical_accuracy(q.get("expected_numbers", []), answer)
                row["unsupported_numbers"] = float(len(res["checks"]["unsupported_numbers"]) > 0)
                if judge:
                    tj = time.perf_counter()
                    g, claims = judge_grounding(service.llm, answer, context_text)
                    judge_s += time.perf_counter() - tj
                    if g is not None:
                        row["grounding"], row["grounding_method"] = g, "llm_judge"
                        per_q[q["id"]]["claims"] = claims
                if row.get("grounding") is None:
                    row["grounding"], row["grounding_method"] = lexical_grounding(answer, context_text), "lexical"
                if q["category"] == "conflict":
                    row["conflict_handled"] = float(numerical_accuracy(q.get("expected_numbers", []), answer) == 1.0
                                                    and len({(c["doc_name"], c["page"]) for c in cites}) >= 2)
                if q["category"] == "calculation":
                    calc = res.get("calculation")
                    row["calculation_verified"] = float(bool(calc and calc["all_verified"]))
                if not cites:
                    fail(q, "no_citation", "answer has no valid citation")
                if res["checks"]["invalid_citations"]:
                    fail(q, "invalid_citation", f"cites sources that do not exist: {res['checks']['invalid_citations']}")
                if row["numerical_accuracy"] is not None and row["numerical_accuracy"] < 1:
                    fail(q, "wrong_number", f"expected {q.get('expected_numbers')} in the answer")
                if row["completeness"] is not None and row["completeness"] < 0.5:
                    fail(q, "incomplete", f"covers {row['completeness']:.0%} of key points {q.get('key_points')}")
                if row["unsupported_numbers"]:
                    fail(q, "unsupported_number", f"numbers not found in the evidence: {res['checks']['unsupported_numbers']}")
            elif answerable_q and abstained:
                fail(q, "false_abstention", "declined to answer an answerable question")
            elif not answerable_q and not abstained:
                fail(q, "missed_abstention", "answered a question the documents cannot answer")
            t = res["timings"]
            row.update(total_ms=t.get("total_ms"), retrieval_ms=t.get("retrieval_ms", 0) + t.get("rerank_ms", 0),
                       generation_ms=t.get("generation_ms"), ttft_ms=t.get("time_to_first_token_ms"))
            rows.append(row)
            per_q[q["id"]].update(answer=answer, abstained=abstained, citations=[[c["doc_name"], c["page"]] for c in cites],
                                  scores={k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                                          if k not in ("category", "answerable")})
            verdict = "abstained" if abstained else f"{len(cites)} citation(s)"
            say(f"[{i}/{len(ans_qs)}] answer   {(t.get('total_ms') or 0) / 1000:5.1f} s  {verdict:<14} {q['question'][:60]}")
        unans = [r for r in rows if not r["answerable"]]
        ans = [r for r in rows if r["answerable"]]
        lat = lambda key: [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        metric_keys = ["grounding", "citation_validity", "citation_accuracy", "citation_coverage", "completeness",
                       "numerical_accuracy", "unsupported_numbers", "conflict_handled", "calculation_verified"]
        summary = {k: v for k, v in mean_dicts(ans).items() if k in metric_keys}
        summary.update({
            "abstention_accuracy": round(statistics.fmean([r["abstention_correct"] for r in rows]), 4) if rows else None,
            "correct_abstention_rate": round(statistics.fmean([float(r["abstained"]) for r in unans]), 4) if unans else None,
            "false_abstention_rate": round(statistics.fmean([float(r["abstained"]) for r in ans]), 4) if ans else None,
            "answered": len(rows), "errors": len(ans_qs) - len(rows),
            "grounding_method": "llm_judge" if any(r.get("grounding_method") == "llm_judge" for r in rows) else "lexical",
        })
        latency = {name: _lat(lat(key)) for name, key in (("total", "total_ms"), ("retrieval_and_rerank", "retrieval_ms"),
                                                          ("generation", "generation_ms"), ("time_to_first_token", "ttft_ms"))}
        generation = {"summary": summary, "latency_ms": latency}
        cats = defaultdict(list)
        for r in rows:
            cats[r["category"]].append(r)
        gen_by_cat = {c: {k: v for k, v in mean_dicts(rs).items()
                          if k in metric_keys + ["abstention_correct", "total_ms"]} | {"n": len(rs)}
                      for c, rs in cats.items()}
        stage_s["answers"] = round(time.perf_counter() - t_stage - judge_s, 1)
        checks_run += [f"answers: {len(ans_qs)} questions answered by {getattr(service.llm, 'name', 'LLM')}",
                       "deterministic: citation validity/accuracy/coverage, completeness (key points), "
                       "numerical accuracy, unsupported numbers, abstention, conflicts, verified calculations",
                       "latency: total, retrieval+rerank, time to first token, generation"]
        if judge:
            stage_s["llm_judge"] = round(judge_s, 1)
            checks_run.append("grounding: LLM-as-judge on every answered question")
        else:
            checks_run.append("grounding: lexical (answer words and numbers found in the evidence)")
            checks_skipped["llm_judge"] = ("quick mode (use --mode full)" if mode == "quick" else "disabled with --no-judge")
    if mode == "quick":
        checks_skipped["full_question_set"] = (f"quick mode scores retrieval on {len(answerable)} and answers on "
                                               f"{len(ans_qs)} of the {len(all_q)} questions (use --mode full)")

    s = settings
    return {
        "meta": {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode,
                 "dataset": str(s.eval_dataset), "questions_total": len(all_q),
                 "questions_retrieval": len(answerable), "questions_answered": len(ans_qs) if generation else 0,
                 "documents": sorted(names), "missing_documents": missing,
                 "embed_model": s.embed_model, "rerank_model": s.rerank_model,
                 "llm": getattr(service.llm, "name", None) if generation else None,
                 "params": {"retrieve_k": s.retrieve_k, "rerank_k": s.rerank_k, "context_k": s.context_k,
                            "abstain_threshold": s.abstain_threshold, "chunk_words": s.chunk_words,
                            "prompt_words_per_source": s.prompt_words_per_source},
                 "checks_run": checks_run, "checks_skipped": checks_skipped, "stage_seconds": stage_s},
        "retrieval": retrieval,
        "retrieval_by_category": retrieval_by_category,
        "generation": generation,
        "generation_by_category": gen_by_cat,
        "failures": failures,
        "per_question": list(per_q.values()),
    }


def _f(v) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def to_markdown(r: dict) -> str:
    m = r["meta"]
    lines = [f"# Evaluation report ({m['mode']} mode)", "",
             f"- Run: {m['timestamp']}",
             f"- Questions: {m['questions_retrieval']} for retrieval, {m['questions_answered']} answered "
             f"(dataset has {m['questions_total']})",
             f"- Embeddings: `{m['embed_model']}` · Reranker: `{m['rerank_model']}` · LLM: `{m['llm'] or 'not run'}`",
             f"- Params: {m['params']}", f"- Time per stage (s): {m['stage_seconds']}", ""]
    if m.get("pdf"):
        lines[2:2] = [f"- PDF: {m['pdf']} (questions generated automatically from it: they reuse its wording, so "
                      f"scores are optimistic compared with real user questions)"]
    if m["missing_documents"]:
        lines += [f"> **Missing documents** (their questions score 0): {', '.join(m['missing_documents'])}", ""]
    lines += ["## Checks", ""] + [f"- ran: {c}" for c in m["checks_run"]] + \
             [f"- skipped: {k} ({v})" for k, v in m["checks_skipped"].items()]
    lines += ["", "## Retrieval (page-level relevance)", "",
              "| Mode | " + " | ".join(HEADLINE) + " | p50 ms | p95 ms |", "|---" * (len(HEADLINE) + 3) + "|"]
    for mode, v in r["retrieval"].items():
        lat = v.get("latency_ms", {})
        lines.append(f"| {mode} | " + " | ".join(f"{v.get(k, 0):.3f}" for k in HEADLINE)
                     + f" | {lat.get('p50', '-')} | {lat.get('p95', '-')} |")
    lines += ["", "### Hybrid + rerank by question category", "", "| Category | " + " | ".join(HEADLINE) + " |",
              "|---" * (len(HEADLINE) + 1) + "|"]
    for c, v in sorted(r["retrieval_by_category"].items()):
        lines.append(f"| {c} | " + " | ".join(f"{v.get(k, 0):.3f}" for k in HEADLINE) + " |")
    g = r.get("generation")
    if g:
        lines += ["", "## Answers", "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {_f(v)} |" for k, v in g["summary"].items()]
        lines += ["", "## Latency (ms)", "", "| Stage | n | mean | p50 | p90 | p95 | max |", "|---|---|---|---|---|---|---|"]
        for k, v in g["latency_ms"].items():
            lines.append(f"| {k} | {v.get('n', 0)} | " + " | ".join(str(v.get(x, "-")) for x in ("mean", "p50", "p90", "p95", "max")) + " |")
        lines += ["", "## By category", ""]
        for c, v in sorted(r["generation_by_category"].items()):
            lines.append(f"- **{c}** (n={v.get('n')}): " + ", ".join(f"{k}={val:.2f}" for k, val in v.items()
                                                                      if k != "n" and isinstance(val, float)))
    lines += ["", f"## Failed cases ({len(r['failures'])})", ""]
    lines += [f"- `{f['id']}` [{f['category']}] **{f['kind']}**: {f['detail']}  \n  _{f['question']}_" for f in r["failures"]] \
        or ["None."]
    return "\n".join(lines) + "\n"


def save(result: dict, settings: Settings, tag: str = "") -> Path:
    """data/eval_results/<mode>[_<pdf>]_latest.json + report_<mode>[_<pdf>].md, and a timestamped copy in runs/."""
    out = settings.eval_results_dir
    (out / "runs").mkdir(parents=True, exist_ok=True)
    name = result["meta"]["mode"] + (f"_{tag}" if tag else "")
    stamp = result["meta"]["timestamp"].replace(":", "").replace("-", "")[:15]
    text = json.dumps(result, indent=1)
    (out / "runs" / f"{name}_{stamp}.json").write_text(text, encoding="utf-8")
    (out / f"{name}_latest.json").write_text(text, encoding="utf-8")
    (out / f"report_{name}.md").write_text(to_markdown(result), encoding="utf-8")
    return out / f"report_{name}.md"
