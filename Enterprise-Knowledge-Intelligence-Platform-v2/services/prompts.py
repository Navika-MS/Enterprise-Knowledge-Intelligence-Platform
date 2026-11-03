"""Prompt templates. Sources are labelled [S1]..[Sn]; small models cite short ids far more
reliably than full file names, and the server maps ids back to (document, page)."""
from __future__ import annotations

import re

from schemas import ScoredChunk
from services.query import _QUESTION_WORDS, page_reference

_WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")
_STOP = set("""a an the of to in on for and or is are was were be by with what which who how when where
does do did this that these those it its as at from according please tell me about""".split())

ABSTAIN_TEXT = "I could not find sufficient evidence in the provided documents to answer this question."

SYSTEM_PROMPT = f"""You are an enterprise document assistant. You answer strictly from the numbered SOURCES.

Rules:
1. Use only facts stated in the SOURCES. Never use outside knowledge or guess.
2. End every sentence that states a fact with its citation(s), e.g. [S1] or [S2][S4].
3. If the SOURCES contain information that answers the question, even partly or under different wording
   (e.g. "types of learning" for "kinds of ML"), answer with it. Only if NONE of the SOURCES is relevant,
   reply exactly: "{ABSTAIN_TEXT}"
4. If the question has several parts, answer each part. If one part is not covered, say
   "The documents do not specify ..." for that part instead of guessing.
   For "list" questions, list every item the SOURCES name, each with its citation.
5. Keep table meaning intact: name the row, the column and the unit (e.g. "Tier 1 hotel cap: USD 180 per night [S2]").
6. If sources disagree, say so explicitly: give each value with its own citation and mention
   dates/versions if the sources state them. Do not silently pick one.
7. If a VERIFIED CALCULATION is given, use its result exactly and show the formula; never do your own arithmetic.
8. Figure descriptions come from automated chart reading; treat them as evidence but mention when a value comes from a chart.
9. Be concise: a direct answer in 1 to 4 sentences, or short bullet points when listing.
10. If asked for a diagram, figure or picture: explain what the SOURCES say about it, and say the figure
    itself is an image on that page of the PDF (the user can click the citation to see the page).
11. If asked what a page contains, summarise the SOURCES from that page as short bullet points."""


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1}


def trim_for_prompt(text: str, question: str, max_words: int) -> str:
    """Keep the part of a chunk that matters for the question, so the LLM reads ~120 words per
    source instead of ~300 (on a CPU, every prompt token costs time before the first word).
    Text: the window of consecutive sentences with the most question terms.
    Tables: the header row plus the rows that mention question terms."""
    if not max_words or len(text.split()) <= max_words:
        return text
    q = _terms(question)
    lines = text.split("\n")
    if sum(l.lstrip().startswith("|") for l in lines) >= 3:          # markdown table
        head = [l for l in lines if not l.lstrip().startswith("|")]
        rows = [l for l in lines if l.lstrip().startswith("|")]
        keep_rows, body = rows[:2], rows[2:]
        ranked = sorted(range(len(body)), key=lambda i: -len(q & _terms(body[i])))
        chosen, words = set(), sum(len(l.split()) for l in head + keep_rows)
        for i in ranked:
            if words + len(body[i].split()) > max_words * 1.5 and chosen:
                break
            chosen.add(i)
            words += len(body[i].split())
        return "\n".join(head + keep_rows + [body[i] for i in sorted(chosen)])
    sents = re.split(r"(?<=[.!?;:])\s+|\n+", text)
    sents = [x for x in sents if x.strip()]
    best, best_score = (0, 0), -1.0
    for i in range(len(sents)):
        words, score, j = 0, 0.0, i
        while j < len(sents) and words + len(sents[j].split()) <= max_words:
            words += len(sents[j].split())
            score += len(q & _terms(sents[j]))
            j += 1
        if j == i:                                   # one very long sentence
            j, score = i + 1, len(q & _terms(sents[i]))
        if score > best_score:
            best, best_score = (i, j), score
    i, j = best
    out = " ".join(sents[i:j])
    words = out.split()
    if len(words) > max_words * 1.3:
        out = " ".join(words[:max_words]) + " …"
    return ("… " if i > 0 else "") + out + (" …" if j < len(sents) and not out.endswith("…") else "")


_LIST_Q = re.compile(r"^\s*(list|name|enumerate|give|mention|what are|which are)\b|\b(types|kinds|categories|"
                     r"examples|steps|stages|advantages|disadvantages|differences|features|all the)\b", re.I)


def is_list_question(question: str) -> bool:
    """Questions whose answer is spread over a list need more of each source."""
    return bool(_LIST_Q.search(question))


def word_budget(question: str, max_words: int) -> int:
    if not max_words:
        return max_words
    if page_reference(question) is not None:
        return max_words * 3                 # "content of page 56": the page itself is the answer
    return int(max_words * 1.75) if is_list_question(question) else max_words


def keyword_coverage(question: str, texts: list[str]) -> float:
    """Best share of the question's key words found in one of the texts (0..1)."""
    terms = {t for t in _terms(question) if t not in _QUESTION_WORDS and not t.isdigit()}
    if not terms:
        return 0.0
    return max((len(terms & _terms(t)) / len(terms) for t in texts), default=0.0)


def format_sources(sources: list[tuple[str, ScoredChunk]], question: str = "", max_words: int = 0) -> str:
    parts = []
    for sid, sc in sources:
        c = sc.chunk
        meta = f"{c.doc_name} | page {c.page} | {c.content_type}" + (f" | section: {c.section}" if c.section else "")
        parts.append(f"[{sid}] ({meta})\n{trim_for_prompt(c.text, question, word_budget(question, max_words))}")
    return "\n\n".join(parts)


def build_messages(question: str, sources: list[tuple[str, ScoredChunk]], extra_blocks: list[str],
                   max_words: int = 0, focus: str = "") -> list[dict]:
    """focus: the question with abbreviations spelled out, used to pick the relevant part of each source."""
    user = f"SOURCES:\n{format_sources(sources, focus or question, max_words)}\n\n"
    for block in extra_blocks:
        user += f"{block}\n\n"
    user += f"QUESTION: {question}\n\nAnswer with citations:"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def conflict_block(conflicts) -> str:
    lines = ["POSSIBLE CONFLICTS detected between sources (verify and explain them if relevant):"]
    for c in conflicts:
        lines.append(f"- {c.topic}: {c.a_value} [{c.a_sid}] vs {c.b_value} [{c.b_sid}]")
    return "\n".join(lines)
