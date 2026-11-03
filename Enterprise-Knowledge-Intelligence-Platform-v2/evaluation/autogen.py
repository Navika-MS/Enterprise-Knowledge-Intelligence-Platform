"""Build a labelled question set from ANY PDF, without an LLM (fast and repeatable).

Used by `python evaluate.py --pdf file.pdf`. From the indexed chunks of that PDF it writes:
  definition  "What is X?" from sentences like "X is a ..." / "X refers to ..."
  list        "What are the three types of X?" from "X can be classified into three types"
  fact        a sentence with one number blanked out ("Employees get ___ days of sick leave per year")
  unanswerable  general-knowledge questions whose topic does not appear in the PDF (tests that the
                system declines instead of answering from the LLM's own memory)
Each answerable question is labelled with a phrase copied from its source sentence ("contains"), and
key points taken from the rest of that sentence, so the normal metrics apply unchanged.

Limitation: the questions reuse the document's own wording, so they are easier than real user
questions (retrieval scores come out higher). Write your own questions for a harder test.
"""
from __future__ import annotations

import re

from vector_store.store import tokenize

_STOP = set("""a an the of to in on for and or is are was were be been by with as at from that this these those it its
which who whom what when where why how can could may might will would shall should into than then there their
they them we our you your he she his her also such other some any all each one two three not no more most very
used use using based called known""".split())
_BAD_SUBJECT = re.compile(r"^(it|this|that|these|those|there|they|he|she|we|you|i|here|which|what|one|each|such|"
                          r"the following|following|example|for example|figure|table|fig|if|below|above|now|let|note|"
                          r"so|thus|hence|in|on|as|where|when|because|most|more|then|its|their|our|all|both|for|to|of|by|with|and|or)\b", re.I)
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w.]*\d)(\s*%|\s+(?:days?|hours?|weeks?|months?|"
                  r"years?|minutes?|per\s?cent|percent|USD|INR|EUR|dollars?|rupees?|employees?|times|km|kg|GB|MB))?")
_DEF = re.compile(r"^(?:(?:an?|the)\s+)?([A-Za-z][\w\-()/ ]{1,60}?)\s+(is|are|refers to|is defined as|is called|means)\s+"
                  r"((?:an?|the|one|any|used|called|defined|another|also|a type|the process|the problem)\b.{20,400})$", re.I)
_LIST = re.compile(r"([A-Za-z][\w\- ]{2,60}?)\s+(?:can be|are|is|may be)\s+(?:broadly\s+)?(?:classified|divided|categori[sz]ed|"
                   r"grouped|split)\s+into\s+(two|three|four|five|six|seven)\s+(types|kinds|categories|classes|groups|parts)", re.I)
_REF_WORDS = {"table", "figure", "fig", "section", "chapter", "unit", "page", "eq", "equation", "step", "appendix",
              "iso", "version", "grade", "level", "no", "number", "item", "rule", "clause", "article"}
# a bare number (no unit) only counts as a fact after words like these ("is 0.5", "up to 1", "above 10")
_QUANTITY_WORDS = {"is", "are", "was", "were", "be", "of", "at", "to", "than", "by", "within", "least", "most", "about",
                   "approximately", "equals", "exactly", "around", "over", "under", "above", "below", "only", "maximum",
                   "minimum", "up", "every", "per", "equal", "set", "costs", "cost", "pay", "paid", "receive", "receives"}
_OFF_TOPIC = [
    ("Who won the 2018 FIFA World Cup?", {"fifa", "football", "world cup"}),
    ("What is the boiling point of mercury?", {"mercury", "boiling"}),
    ("How do you bake a chocolate cake?", {"cake", "chocolate", "bake"}),
    ("What is the capital city of Australia?", {"australia", "canberra"}),
    ("Who painted the Mona Lisa?", {"mona lisa", "painted", "painting"}),
    ("What is the population of Tokyo?", {"tokyo", "population"}),
]


def _sentences(text: str) -> list[str]:
    text = re.sub(r"(?m)^\s*\d{1,4}\s*$", " ", text)       # page numbers on their own line
    flat = re.sub(r"\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])", flat) if 6 <= len(s.split()) <= 70]


def _key_points(predicate: str, subject: str, n: int = 3) -> list[str]:
    subj = set(tokenize(subject))
    words = [w for w in tokenize(predicate) if w not in _STOP and w not in subj and len(w) > 3 and not w.isdigit()]
    seen, out = set(), []
    for w in sorted(words, key=len, reverse=True):     # longer words are more specific
        if w not in seen:
            seen.add(w)
            out.append(w)
        if len(out) == n:
            break
    return out


def _phrase(sentence: str, words: int = 9) -> str:
    return " ".join(sentence.split()[:words])


def _fact(sentence: str, page: int):
    """Blank out one number (preferably one with a unit) in a factual sentence."""
    if not 8 <= len(sentence.split()) <= 40 or re.match(r"^\s*[\d(]", sentence) or "=" in sentence:
        return None
    nums = list(_NUM.finditer(sentence))
    if not 1 <= len(nums) <= 2:
        return None
    m = next((n for n in nums if n.group(2)), nums[0])
    value = m.group(1)
    before, after = sentence[:m.start(1)], sentence[m.end(1):]
    money = before[-1:] in ("$", "₹", "€", "£")
    words_b = [w for w in (w.strip("$₹€£") for w in before.split()) if w]
    prev = words_b[-1] if words_b else ""
    unit = bool(m.group(2)) or money
    if (before[-1:] not in (" ", "$", "₹", "€", "£") or (after[:1] not in ("", " ", ",", ".", ";", "%", "'", "’") and not unit) or
            not re.fullmatch(r"[a-z][a-z'’-]+", prev.lower()) or not prev[:1].islower()
            or prev.lower() in _REF_WORDS or (not unit and prev.lower() not in _QUANTITY_WORDS)
            or (not unit and not re.match(r"\s*([,.;)]|$|[a-z]+s\b|and\b|or\b)", after)) or sum(w.isalpha() for w in sentence.split()) < 0.6 * len(sentence.split())):
        return None   # section/figure numbers, codes like ISO 9001:2015, symbols: not facts
    try:
        number = float(value.replace(",", ""))
    except ValueError:
        return None
    if 1900 <= number <= 2100 and not m.group(2):     # a bare year: too easy to guess, skip
        return None
    masked = sentence[:m.start(1)] + "___" + sentence[m.end(1):]
    words_before = sentence[:m.start(1)].split()
    phrase = " ".join(words_before[-8:]) if len(words_before) >= 4 else _phrase(sentence)
    return {"page": page, "cat": "fact", "q": f'According to the document, what number goes in the blank: "{masked}"',
            "phrase": phrase, "kp": [], "nums": [int(number) if number.is_integer() else number], "ref": sentence}


def _spread(items: list[dict], n: int) -> list[dict]:
    """Pick n items spread evenly over the document (not all from the first pages)."""
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def generate(chunks, doc_name: str, max_questions: int = 12, unanswerable: int = 3) -> dict:
    chunks = sorted((c for c in chunks if c.doc_name == doc_name and c.content_type in ("text", "ocr")),
                    key=lambda c: (c.page, c.id))
    defs, lists, facts, seen_subjects = [], [], [], set()
    for c in chunks:
        for s in _sentences(c.text):
            m = _LIST.search(s)
            if m:
                subject = m.group(1).strip()
                key = subject.lower()
                if not _BAD_SUBJECT.match(subject) and key not in seen_subjects and len(subject.split()) <= 6:
                    seen_subjects.add(key)
                    lists.append({"page": c.page, "cat": "list",
                                  "q": f"What are the {m.group(2).lower()} {m.group(3).lower()} of {subject}?",
                                  "phrase": _phrase(s[m.start():]), "kp": [], "nums": [], "ref": s})
                continue
            m = _DEF.match(s)
            if m and "=" not in s:
                subject, verb, pred = m.group(1).strip(" ,;:"), m.group(2).lower(), m.group(3)
                words = subject.lower().split()
                generic = len(words) == 1 and subject.islower() and s.lower().startswith("the ")
                if (not _BAD_SUBJECT.match(subject) and subject.lower() not in seen_subjects and 1 <= len(words) <= 5
                        and len(set(words)) == len(words) and not generic and subject.lower() not in _STOP
                        and not pred.lstrip().startswith(":")):
                    kp = _key_points(pred, subject)
                    if len(kp) >= 2:
                        seen_subjects.add(subject.lower())
                        be = "are" if verb == "are" else "is"
                        defs.append({"page": c.page, "cat": "definition", "q": f"What {be} {subject}?",
                                     "phrase": _phrase(s), "kp": kp, "nums": [], "ref": s})
                        continue
            fact = _fact(s, c.page)
            if fact:
                facts.append(fact)

    # mix the kinds and spread them over the document
    pools = [p for p in (_spread(defs, max_questions), _spread(facts, max_questions), _spread(lists, max(1, max_questions // 4))) if p]
    picked, i = [], 0
    while len(picked) < max_questions and any(pools):
        pool = pools[i % len(pools)]
        if pool:
            picked.append(pool.pop(0))
        i += 1
        pools = [p for p in pools if p] or []
    picked.sort(key=lambda x: x["page"])
    questions = []
    for i, p in enumerate(picked, start=1):
        questions.append({"id": f"a{i:02d}", "question": p["q"], "category": p["cat"], "answerable": True,
                          "relevant": [{"doc": doc_name, "contains": p["phrase"]}],
                          "reference_answer": p["ref"], "key_points": p["kp"], "expected_numbers": p["nums"]})

    full_text = " ".join(c.text.lower() for c in chunks)
    off = [q for q, topics in _OFF_TOPIC if not any(t in full_text for t in topics)][:unanswerable]
    for i, q in enumerate(off, start=1):
        questions.append({"id": f"u{i:02d}", "question": q, "category": "unanswerable", "answerable": False,
                          "relevant": [], "reference_answer": "Not in the document.", "key_points": [],
                          "expected_numbers": []})
    return {"description": f"Generated automatically from {doc_name}: definition and list questions whose evidence "
                           f"is a phrase copied from the PDF, plus off-topic questions it cannot answer. "
                           f"Edit this file and pass it with --dataset to make the test harder.",
            "generated": True, "questions": questions}
