"""The question-answering pipeline. Produces a stream of events so the UI can show evidence
first and then the answer token by token.

retrieve (per sub-question) -> select context -> abstain? -> calculation? -> conflicts? ->
stream LLM answer -> verify citations and numbers -> final event
"""
from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from typing import Iterator, Optional

from config import Settings
from schemas import ScoredChunk
from services.retriever import HybridRetriever
from services.calculator import needs_calculation, plan_and_compute
from services.conflicts import detect_conflicts
from services.llm import LLM, LLMError
from services.numbers import close, numbers_in
from services.prompts import ABSTAIN_TEXT, build_messages, conflict_block, format_sources, keyword_coverage
from services.query import page_reference

CITE_RE = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")
ABSTAIN_PATTERNS = re.compile(r"could not find sufficient evidence|do(es)? not (contain|provide|mention) (any )?(information|evidence)|"
                              r"no (relevant )?information (is )?(available|provided|found)", re.I)


def split_question(q: str) -> list[str]:
    """Split multi-part questions so each part gets its own retrieval (helps completeness)."""
    parts = [p.strip(" ,.") for p in re.split(r"\?|;|\band also\b|\bas well as\b|\balso,", q) if p.strip(" ,.")]
    parts = [p for p in parts if len(p.split()) >= 3]
    return parts if len(parts) > 1 else [q]


def parse_citations(text: str) -> list[str]:
    ids = []
    for m in CITE_RE.finditer(text):
        for sid in re.split(r"\s*[,;]\s*", m.group(1)):
            if sid not in ids:
                ids.append(sid)
    return ids


def is_abstention(text: str) -> bool:
    head = text.strip()[:300]
    return bool(ABSTAIN_PATTERNS.search(head)) and len(parse_citations(text)) == 0


class AnswerEngine:
    def __init__(self, retriever: HybridRetriever, llm: Optional[LLM], settings: Settings):
        self.retriever, self.llm, self.s = retriever, llm, settings
        self._cache: OrderedDict = OrderedDict()
        self._cache_lock = threading.Lock()

    # ------------------------------------------------------------------ context
    def select_context(self, question: str, doc_ids: Optional[set[str]], timings: dict) -> tuple[list[ScoredChunk], list[ScoredChunk]]:
        """Returns (context chunks for the LLM, all retrieved candidates for the evidence panel)."""
        page = page_reference(question)
        if page is not None:
            # "content of pg 56": the user named the page, so use that page itself instead of searching
            on_page = [c for c in self.retriever.store.chunks
                       if c.page == page and (not doc_ids or c.doc_id in doc_ids)][:4]
            if on_page:
                timings["retrieval_ms"] = 0.0
                picked = [ScoredChunk(c, 1.0) for c in on_page]
                return picked, picked
        subqs = split_question(question)
        per_q: list[list[ScoredChunk]] = []
        for sq in [question] + (subqs if len(subqs) > 1 else []):
            t: dict = {}
            per_q.append(self.retriever.search(sq, k=max(self.s.context_k, 8), doc_ids=doc_ids, timings=t))
            for key, v in t.items():
                timings[key] = round(timings.get(key, 0) + v, 1)
        # Round-robin across sub-questions so every part of the question gets evidence
        context, seen = [], set()
        depth = 0
        while len(context) < self.s.context_k and depth < max(len(r) for r in per_q):
            for results in per_q:
                if depth < len(results):
                    sc = results[depth]
                    if sc.chunk.id not in seen and sc.score >= self.s.min_context_score:
                        seen.add(sc.chunk.id)
                        context.append(sc)
                        if len(context) >= self.s.context_k:
                            break
            depth += 1
        candidates = {sc.chunk.id: sc for res in per_q for sc in res}
        all_ranked = sorted(candidates.values(), key=lambda s: s.score, reverse=True)
        return context, all_ranked

    # ------------------------------------------------------------------ answer
    def answer_stream(self, question: str, doc_ids: Optional[set[str]] = None, use_cache: bool = True) -> Iterator[dict]:
        question = question.strip()
        key = (question.lower(), tuple(sorted(doc_ids or [])), self.retriever.store.version,
               getattr(self.llm, "name", "none"))
        if use_cache:
            with self._cache_lock:
                cached = self._cache.get(key)
            if cached:
                yield cached["evidence"]
                yield {"type": "token", "text": cached["final"]["answer"]}
                yield {**cached["final"], "cached": True,
                       "timings": {**cached["final"]["timings"], "total_ms": 0.0}}
                return

        t_start = time.perf_counter()
        timings: dict = {}
        yield {"type": "status", "stage": "retrieving"}
        context, ranked = self.select_context(question, doc_ids, timings)
        sources = [(f"S{i + 1}", sc) for i, sc in enumerate(context)]
        sid_of = {sc.chunk.id: sid for sid, sc in sources}
        top = max((sc.score for sc in context), default=0.0)
        evidence = {"type": "evidence", "top_score": round(top, 4), "timings": dict(timings),
                    "items": [{**sc.to_dict(), "sid": sid_of.get(sc.chunk.id), "in_context": sc.chunk.id in sid_of}
                              for sc in ranked[:10]]}
        yield evidence

        def finish(answer: str, abstained: bool, reason: str = "", calc=None, conflicts=(), llm_error: str = ""):
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
            final = self._finalize(question, answer, sources, abstained, reason, calc, list(conflicts), timings, top)
            if llm_error:
                final["error"] = llm_error
            elif use_cache:
                with self._cache_lock:
                    self._cache[key] = {"evidence": evidence, "final": final}
                    while len(self._cache) > self.s.cache_size:
                        self._cache.popitem(last=False)
            return final

        # ---- abstain before calling the LLM when evidence is weak ----------
        # Weak = low reranker score AND the question's key words are mostly absent from the evidence.
        # (Rerankers score typos, short or oddly phrased questions low even when the PDF covers them;
        # then the LLM decides, and it still declines when the sources don't answer.)
        focus = self.retriever.expand(question)
        coverage = keyword_coverage(focus, [sc.chunk.text for sc in ranked[:10]])
        if not context or (top < self.s.abstain_threshold and coverage < 0.67):
            yield {"type": "token", "text": ABSTAIN_TEXT}
            yield finish(ABSTAIN_TEXT, True, f"top evidence score {top:.2f} is below the threshold "
                                             f"{self.s.abstain_threshold} and only {coverage:.0%} of the key words were found")
            return
        if self.llm is None:
            msg = "No LLM is configured. Showing retrieved evidence only."
            yield {"type": "token", "text": msg}
            yield finish(msg, False, llm_error="no llm")
            return

        extra, calc, conflicts = [], None, []
        source_texts = {sid: sc.chunk.text for sid, sc in sources}
        try:
            if needs_calculation(question):
                yield {"type": "status", "stage": "calculating"}
                t0 = time.perf_counter()
                calc = plan_and_compute(question, format_sources(sources, focus, self.s.prompt_words_per_source),
                                        source_texts, self.llm)
                timings["calculation_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                if calc:
                    extra.append(calc.prompt_block())
                    yield {"type": "calculation", **calc.to_dict()}
            conflicts = detect_conflicts(question, sources)
            if conflicts:
                extra.append(conflict_block(conflicts))
                yield {"type": "conflicts", "items": [c.to_dict() for c in conflicts]}

            yield {"type": "status", "stage": "generating"}
            t0 = time.perf_counter()
            first = None
            pieces = []
            for piece in self.llm.stream(build_messages(question, sources, extra, self.s.prompt_words_per_source, focus)):
                if first is None:
                    first = time.perf_counter()
                    timings["time_to_first_token_ms"] = round((first - t_start) * 1000, 1)
                    timings["llm_first_token_ms"] = round((first - t0) * 1000, 1)   # LLM only (prompt reading)
                pieces.append(piece)
                yield {"type": "token", "text": piece}
            timings["generation_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        except LLMError as e:
            msg = f"The language model is unavailable ({e}). The retrieved evidence is shown on the right."
            yield {"type": "token", "text": msg}
            yield finish(msg, False, calc=calc, conflicts=conflicts, llm_error=str(e))
            return

        answer = "".join(pieces).strip()
        abstained = is_abstention(answer)
        yield finish(answer, abstained, "model reported insufficient evidence" if abstained else "", calc, conflicts)

    def answer(self, question: str, doc_ids: Optional[set[str]] = None, use_cache: bool = True) -> dict:
        result: dict = {}
        for ev in self.answer_stream(question, doc_ids, use_cache):
            if ev["type"] in ("evidence", "calculation", "conflicts"):
                result[ev["type"]] = ev
            elif ev["type"] == "final":
                result.update(ev)
        return result

    # ------------------------------------------------------------------ checks
    def _finalize(self, question, answer, sources, abstained, reason, calc, conflicts, timings, top) -> dict:
        by_sid = {sid: sc for sid, sc in sources}
        cited = parse_citations(answer)
        valid = [s for s in cited if s in by_sid]
        invalid = [s for s in cited if s not in by_sid]

        # Every number in the answer should come from a cited source or the verified calculation
        body = CITE_RE.sub(" ", answer)
        allowed = [n for s in (valid or by_sid) for n in numbers_in(by_sid[s].chunk.text)]
        if calc:
            allowed += [calc.result] + [o.value for o in calc.operands]
        unsupported = sorted({n for n in numbers_in(body) if not any(close(n, a) for a in allowed)
                              and not (n.is_integer() and 0 <= n <= 10)})

        sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if len(s.split()) >= 5
                     and not s.strip().startswith("#")]
        with_cite = [s for s in sentences if CITE_RE.search(s)]
        coverage = round(len(with_cite) / len(sentences), 3) if sentences else (1.0 if abstained else 0.0)

        citations = [{"sid": s, "chunk_id": by_sid[s].chunk.id, "doc_id": by_sid[s].chunk.doc_id,
                      "doc_name": by_sid[s].chunk.doc_name, "page": by_sid[s].chunk.page,
                      "content_type": by_sid[s].chunk.content_type, "score": round(by_sid[s].score, 4)}
                     for s in valid]
        return {
            "type": "final",
            "question": question,
            "answer": answer,
            "abstained": abstained,
            "abstain_reason": reason,
            "citations": citations,
            "context_ids": [sc.chunk.id for _, sc in sources],
            "context_pages": [[sc.chunk.doc_name, sc.chunk.page] for _, sc in sources],
            "calculation": calc.to_dict() if calc else None,
            "conflicts": [c.to_dict() for c in conflicts],
            "checks": {
                "invalid_citations": invalid,
                "citation_coverage": coverage,
                "unsupported_numbers": unsupported,
                "top_evidence_score": round(top, 4),
            },
            "timings": timings,
            "model": getattr(self.llm, "name", None),
            "cached": False,
        }
