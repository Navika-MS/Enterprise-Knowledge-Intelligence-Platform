"""Lightweight stand-ins for the neural models so tests run offline in seconds."""
import hashlib
import json
import re

import numpy as np

from vector_store.store import tokenize


class HashEmbedder:
    dim = 256

    def _vec(self, text):
        v = np.zeros(self.dim, dtype="float32")
        for t in tokenize(text):
            v[int(hashlib.md5(t.encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class OverlapReranker:
    def score(self, query, passages):
        q = set(tokenize(query))
        return np.array([len(q & set(tokenize(p))) / max(len(q), 1) for p in passages])


class ScriptedLLM:
    """Answers with the first sentence of source S1 and cites it; returns a fixed calc plan in JSON mode."""
    name = "fake/scripted"

    def __init__(self, calc_plan=None):
        self.calc_plan = calc_plan
        self.calls = []

    def stream(self, messages, max_tokens=None):
        user = messages[-1]["content"]
        self.calls.append(user)
        m = re.search(r"\[S1\] \([^)]*\)\n(.+?)(?:\n|$)", user)
        sentence = m.group(1).split(". ")[0].rstrip(".") if m else "Nothing"
        for word in f"{sentence} [S1].".split(" "):
            yield word + " "

    def complete(self, messages, json_mode=False, max_tokens=None):
        self.calls.append(messages[-1]["content"])
        if "fact-checker" in messages[-1]["content"]:
            return json.dumps({"claims": [{"claim": "x", "supported": True}]})
        return json.dumps(self.calc_plan or {"needed": False})

    def health(self):
        return {"ok": True, "detail": "fake"}
