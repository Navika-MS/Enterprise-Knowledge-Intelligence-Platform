"""Index storage: chunk metadata + embeddings on disk, FAISS for dense search, BM25 for keywords.

FAISS IndexFlatIP is exact search. For a few thousand to a few hundred thousand chunks it is
fast enough on CPU and avoids the recall loss of approximate indexes; swap to IndexHNSWFlat
if the corpus grows into the millions.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from schemas import Chunk, DocumentInfo

STOPWORDS = set("""a an and are as at be by for from has have how i in is it its of on or that the
this to was were what when where which who why will with do does did can could should would
our we you your their there than then so if not no but about into per""".split())
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    out = []
    for t in TOKEN_RE.findall(text.lower()):
        if t in STOPWORDS:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]                      # crude plural folding: policies~policie, limits~limit
        out.append(t)
    return out


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class IndexStore:
    def __init__(self, index_dir: Path):
        self.dir = index_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.chunks: list[Chunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self.docs: dict[str, DocumentInfo] = {}
        self.faiss: Optional[faiss.Index] = None
        self.bm25: Optional[BM25Okapi] = None
        self.version = 0                    # bumped on every change; used to invalidate the answer cache
        self._load()

    # ---------- persistence ----------
    def _load(self) -> None:
        cpath, epath, dpath = self.dir / "chunks.jsonl", self.dir / "embeddings.npy", self.dir / "docs.json"
        if not (cpath.exists() and epath.exists() and dpath.exists()):
            return
        self.chunks = [Chunk.from_dict(json.loads(l)) for l in cpath.read_text().splitlines() if l.strip()]
        self.embeddings = np.load(epath)
        self.docs = {d["doc_id"]: DocumentInfo(**d) for d in json.loads(dpath.read_text())}
        self._rebuild()

    def _save(self) -> None:
        _atomic_write(self.dir / "chunks.jsonl",
                      "\n".join(json.dumps(c.to_dict()) for c in self.chunks).encode())
        tmp = self.dir / "embeddings.tmp.npy"
        np.save(tmp, self.embeddings if self.embeddings is not None else np.zeros((0, 1), "float32"))
        os.replace(tmp, self.dir / "embeddings.npy")
        _atomic_write(self.dir / "docs.json", json.dumps([d.__dict__ for d in self.docs.values()], indent=1).encode())

    def _rebuild(self) -> None:
        self.version += 1
        if not self.chunks or self.embeddings is None or len(self.embeddings) == 0:
            self.faiss, self.bm25 = None, None
            return
        index = faiss.IndexFlatIP(self.embeddings.shape[1])
        index.add(self.embeddings)
        self.faiss = index
        self.bm25 = BM25Okapi([tokenize(c.embed_text) for c in self.chunks])

    # ---------- mutation ----------
    def add_document(self, info: DocumentInfo, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        with self.lock:
            self._remove(info.doc_id)
            self.chunks.extend(chunks)
            self.embeddings = embeddings if self.embeddings is None or len(self.embeddings) == 0 \
                else np.vstack([self.embeddings, embeddings])
            self.docs[info.doc_id] = info
            self._rebuild()
            self._save()

    def _remove(self, doc_id: str) -> bool:
        if doc_id not in self.docs:
            return False
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.embeddings = self.embeddings[keep] if self.embeddings is not None else None
        del self.docs[doc_id]
        return True

    def remove_document(self, doc_id: str) -> bool:
        with self.lock:
            removed = self._remove(doc_id)
            if removed:
                self._rebuild()
                self._save()
            return removed

    # ---------- search ----------
    def _allowed(self, doc_ids: Optional[set[str]]) -> Optional[np.ndarray]:
        if not doc_ids:
            return None
        return np.array([c.doc_id in doc_ids for c in self.chunks])

    def bm25_search(self, query: str, k: int, doc_ids: Optional[set[str]] = None) -> list[tuple[int, float]]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        mask = self._allowed(doc_ids)
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def dense_search(self, qvec: np.ndarray, k: int, doc_ids: Optional[set[str]] = None) -> list[tuple[int, float]]:
        if self.faiss is None:
            return []
        # over-fetch when filtering by document, then filter
        fetch = len(self.chunks) if doc_ids else min(k, len(self.chunks))
        scores, idx = self.faiss.search(qvec.reshape(1, -1), fetch)
        out = []
        for i, s in zip(idx[0], scores[0]):
            if i < 0 or (doc_ids and self.chunks[i].doc_id not in doc_ids):
                continue
            out.append((int(i), float(s)))
            if len(out) >= k:
                break
        return out
