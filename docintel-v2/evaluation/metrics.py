"""Retrieval and answer metrics. Relevance is judged at page level: a retrieved chunk is
relevant if its (document, page) is one of the labelled evidence pages for the question."""
from __future__ import annotations

import math
import re
import statistics

from services.numbers import close, numbers_in
from vector_store.store import tokenize

Page = tuple[str, int]


def unique_pages(ranked: list[Page]) -> list[Page]:
    seen, out = set(), []
    for p in ranked:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def precision_at_k(ranked: list[Page], relevant: set[Page], k: int) -> float:
    top = ranked[:k]
    return sum(p in relevant for p in top) / k if k else 0.0


def recall_at_k(ranked: list[Page], relevant: set[Page], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: list[Page], relevant: set[Page]) -> float:
    for i, p in enumerate(ranked, start=1):
        if p in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[Page], relevant: set[Page], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, p in enumerate(ranked[:k], start=1) if p in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def retrieval_scores(ranked: list[Page], relevant: set[Page], ks=(1, 3, 5, 10)) -> dict:
    ranked = unique_pages(ranked)
    out = {"MRR": reciprocal_rank(ranked, relevant)}
    for k in ks:
        out[f"P@{k}"] = precision_at_k(ranked, relevant, k)
        out[f"R@{k}"] = recall_at_k(ranked, relevant, k)
        out[f"NDCG@{k}"] = ndcg_at_k(ranked, relevant, k)
    return out


def mean_dicts(rows: list[dict]) -> dict:
    keys = {k for r in rows for k, v in r.items() if isinstance(v, (int, float)) and v is not None}
    out = {}
    for k in sorted(keys):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        if vals:
            out[k] = round(statistics.fmean(vals), 4)
    return out


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    vals = sorted(vals)
    idx = min(len(vals) - 1, max(0, math.ceil(p / 100 * len(vals)) - 1))
    return round(vals[idx], 1)


# ---------------- answer-level checks (deterministic) ----------------

def key_point_covered(point: str, answer: str) -> bool:
    """A key point is covered if all its numbers appear and most of its words do."""
    nums = numbers_in(point)
    ans_nums = numbers_in(answer)
    if nums and not all(any(close(n, a) for a in ans_nums) for n in nums):
        return False
    words = [t for t in tokenize(point) if not re.fullmatch(r"[\d.]+", t)]
    if not words:
        return True
    ans = set(tokenize(answer))
    return sum(w in ans for w in words) / len(words) >= 0.6


def completeness(key_points: list[str], answer: str) -> float | None:
    if not key_points:
        return None
    return sum(key_point_covered(p, answer) for p in key_points) / len(key_points)


def numerical_accuracy(expected: list[float], answer: str) -> float | None:
    if not expected:
        return None
    found = numbers_in(answer)
    return sum(any(close(e, f) for f in found) for e in expected) / len(expected)


def lexical_grounding(answer: str, context: str) -> float | None:
    """Fallback when no LLM judge: share of answer sentences whose words and numbers appear in the context."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", re.sub(r"\[S\d+[^\]]*\]", "", answer)) if len(s.split()) >= 4]
    if not sentences:
        return None
    ctx_tokens, ctx_nums = set(tokenize(context)), numbers_in(context)
    ok = 0
    for s in sentences:
        toks = [t for t in tokenize(s) if not re.fullmatch(r"[\d.]+", t)]
        word_ok = not toks or sum(t in ctx_tokens for t in toks) / len(toks) >= 0.6
        nums_ok = all(any(close(n, c) for c in ctx_nums) or (n.is_integer() and n <= 10) for n in numbers_in(s))
        ok += word_ok and nums_ok
    return ok / len(sentences)
