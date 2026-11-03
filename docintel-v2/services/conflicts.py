"""Candidate conflict detection between retrieved sources.

We pull simple "facts" (a number with the words around it) from each context chunk. Table rows
give very clean facts (row label + column header -> value). Two facts are a candidate conflict if
they come from different chunks, talk about the same thing (high word overlap, same unit class,
no differing qualifiers such as "Tier 1" vs "Tier 2" or "2023" vs "2024") and the values differ.
Candidates are passed to the LLM, which explains them with both citations.
Heuristic by design: cheap, transparent, and the LLM makes the final call.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from schemas import ScoredChunk
from vector_store.store import tokenize
from services.numbers import NUM_RE, close, fmt, parse_number, unit_of

WINDOW = 7
GENERIC = {"day", "per", "amount", "value", "employee", "policy", "usd", "total", "rate", "maximum", "up"}


@dataclass
class Fact:
    sid: str
    doc_name: str
    page: int
    key: frozenset
    qualifiers: frozenset
    value: float
    unit: str
    text: str


@dataclass
class Conflict:
    topic: str
    a_sid: str
    a_value: str
    a_ref: str
    a_text: str
    b_sid: str
    b_value: str
    b_ref: str
    b_text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _split_key(tokens: list[str]) -> tuple[frozenset, frozenset]:
    words = frozenset(t for t in tokens if not re.fullmatch(r"[\d.]+", t))
    quals = frozenset(t for t in tokens if re.fullmatch(r"[\d.]+", t) or re.fullmatch(r"(q[1-4]|fy\d+|\d{4})", t))
    return words, quals


def _text_facts(sid: str, sc: ScoredChunk) -> list[Fact]:
    facts = []
    for sent in re.split(r"(?<=[.!?])\s+|\n", sc.chunk.text):
        if sent.startswith("|"):
            continue
        for m in NUM_RE.finditer(sent):
            v = parse_number(m.group())
            if v is None or (1900 <= v <= 2100 and "." not in m.group()):
                continue  # skip years as values
            before = sent[: m.start()].split()[-WINDOW:]
            after = sent[m.end():].split()[:3]
            ctx_tokens = tokenize(" ".join(before + after))
            # the value itself is not a qualifier
            ctx_tokens = [t for t in ctx_tokens if not (parse_number(t) is not None and close(parse_number(t), v))]
            words, quals = _split_key(ctx_tokens)
            if len(words) >= 2:
                around = " ".join(sent[max(0, m.start() - 12): m.end() + 12].split())
                facts.append(Fact(sid, sc.chunk.doc_name, sc.chunk.page, words, quals, v,
                                  unit_of(around), " ".join(sent.split())[:220]))
    return facts


def _table_facts(sid: str, sc: ScoredChunk) -> list[Fact]:
    rows = [r for r in sc.chunk.text.split("\n") if r.startswith("|") and not r.startswith("|---")]
    if len(rows) < 2:
        return []
    split = lambda r: [c.strip() for c in r.strip().strip("|").split("|")]
    header, facts = split(rows[0]), []
    for row in rows[1:]:
        cells = split(row)
        for j, cell in enumerate(cells[1:], start=1):
            nums = NUM_RE.findall(cell)
            if len(nums) != 1 or j >= len(header):
                continue
            v = parse_number(nums[0])
            words, quals = _split_key(tokenize(f"{cells[0]} {header[j]}"))
            if v is not None and words:
                facts.append(Fact(sid, sc.chunk.doc_name, sc.chunk.page, words, quals, v,
                                  unit_of(f"{header[j]} {cell}"), f"{cells[0]} / {header[j]}: {cell}"))
    return facts


def detect_conflicts(question: str, sources: list[tuple[str, ScoredChunk]], max_conflicts: int = 3) -> list[Conflict]:
    qwords = set(tokenize(question)) - GENERIC
    facts: list[Fact] = []
    for sid, sc in sources:
        facts += _table_facts(sid, sc) if sc.chunk.content_type == "table" else _text_facts(sid, sc)
    # only facts that are about the question
    facts = [f for f in facts if len((f.key - GENERIC) & qwords) >= 1]
    out, seen = [], set()
    for i, a in enumerate(facts):
        for b in facts[i + 1:]:
            if a.sid == b.sid or a.unit != b.unit or close(a.value, b.value):
                continue
            if a.qualifiers and b.qualifiers and a.qualifiers != b.qualifiers:
                continue
            ka, kb = a.key - GENERIC, b.key - GENERIC
            if not ka or not kb:
                continue
            overlap = len(ka & kb) / min(len(ka), len(kb))
            if overlap < 0.6 or not (ka & kb & qwords):
                continue
            pair = tuple(sorted([(a.sid, a.value), (b.sid, b.value)]))
            if pair in seen:
                continue
            seen.add(pair)
            out.append(Conflict(" ".join(sorted(ka & kb)), a.sid, fmt(a.value), f"{a.doc_name}, p.{a.page}", a.text,
                                b.sid, fmt(b.value), f"{b.doc_name}, p.{b.page}", b.text))
            if len(out) >= max_conflicts:
                return out
    return out
