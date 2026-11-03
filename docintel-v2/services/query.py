"""Query expansion for abbreviations: "List the ML models" also searches for "machine learning".

Expansions come from the documents themselves ("Expectation-Maximization (EM)" teaches EM) plus a
short list of common abbreviations that documents often never spell out. The expansion is added
next to the abbreviation, so the original words still count for keyword and vector search.
"""
from __future__ import annotations

import difflib
import re

COMMON = {
    "ml": "machine learning", "ai": "artificial intelligence", "dl": "deep learning", "nn": "neural network",
    "ann": "artificial neural network", "cnn": "convolutional neural network", "rnn": "recurrent neural network",
    "nlp": "natural language processing", "svm": "support vector machine", "knn": "k nearest neighbours",
    "pca": "principal component analysis", "rl": "reinforcement learning", "llm": "large language model",
    "rag": "retrieval augmented generation", "hr": "human resources", "kpi": "key performance indicator",
    "roi": "return on investment", "faq": "frequently asked questions", "sop": "standard operating procedure",
}
_DEF = re.compile(r"\b((?:[A-Za-z][\w-]*\s+){1,6}?[A-Za-z][\w-]*)\s*\(([A-Z]{2,6})s?\)")
_ACR = re.compile(r"\b([A-Z]{2,6})s?\b")


def _initials_match(words: list[str], acr: str) -> bool:
    letters = "".join(w[0] for part in words for w in part.split("-") if w).lower()
    return letters == acr.lower()


def learn_acronyms(texts) -> dict[str, str]:
    """{"em": "expectation-maximization", ...} from 'Long Form (LF)' patterns whose initials match."""
    found: dict[str, str] = {}
    for text in texts:
        for m in _DEF.finditer(text):
            words, acr = m.group(1).split(), m.group(2)
            for n in range(len(words), 0, -1):          # shortest tail of the phrase whose initials spell it
                if _initials_match(words[-n:], acr):
                    found.setdefault(acr.lower(), " ".join(words[-n:]).lower())
                    break
    return found


def expand(query: str, learned: dict[str, str]) -> str:
    out, seen = query, set()
    for m in _ACR.finditer(query):
        acr = m.group(1).lower()
        long = learned.get(acr) or COMMON.get(acr)
        if long and acr not in seen and long not in query.lower():
            seen.add(acr)
            out = out.replace(m.group(0), f"{m.group(0)} ({long})", 1)
    return out


# ---------------- typos ----------------
_WORD = re.compile(r"[A-Za-z]{4,}")
# everyday question words that a document may not contain: never "correct" these
_QUESTION_WORDS = set("""about above after again against also answer answers anything around because before below between
both briefly compare comparison content contents define definition describe description detail details diagram
difference different does doing done each easy elaborate every example examples explain explanation figure find
found give given help here image images important into just know list main mean meaning mention mentioned more most
much need notes only other page pages picture please points purpose question questions short show simple simply
some steps summarise summarize summary tell than that their them then there these they thing things this those
three through topic topics under used uses using what when where which while whom whose with within without write
your""".split())


def build_vocab(texts) -> dict[str, int]:
    """Word -> count over the indexed documents (the words a query can be corrected to)."""
    counts: dict[str, int] = {}
    for text in texts:
        for w in re.findall(r"[a-z]{3,}", text.lower()):
            counts[w] = counts.get(w, 0) + 1
    return counts


def correct_spelling(query: str, vocab: dict[str, int]) -> str:
    """Fix words that are not in the documents but are one or two letters away from a word that is
    ("decesion tree" -> "decision tree", "defenition" -> "definition"). Words the documents contain
    are never changed, so correct queries stay exactly as typed."""
    if not vocab:
        return query
    out = query
    for m in _WORD.finditer(query):
        word = m.group(0)
        low = word.lower()
        if low in vocab or low in _QUESTION_WORDS or low.upper() == word:   # known word or abbreviation
            continue
        pool = [w for w, n in vocab.items() if n >= 2 and abs(len(w) - len(low)) <= 2 and w[0] == low[0]]
        best = difflib.get_close_matches(low, pool, n=3, cutoff=0.84)
        if best:
            fix = max(best, key=lambda w: (difflib.SequenceMatcher(None, low, w).ratio(), vocab[w]))
            out = re.sub(rf"\b{re.escape(word)}\b", fix, out, count=1)
    return out


# ---------------- "page 56" questions ----------------
_PAGE = re.compile(r"\b(?:page|pg|pp?)\.?\s*(?:no\.?|number|#)?\s*(\d{1,4})\b", re.I)


def page_reference(query: str):
    """56 for "content of pg 56" / "what is on page 56" / "p. 56", else None."""
    m = _PAGE.search(query)
    return int(m.group(1)) if m else None
