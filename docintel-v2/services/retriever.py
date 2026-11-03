"""Hybrid retrieval: BM25 + dense (FAISS) fused with Reciprocal Rank Fusion, then cross-encoder rerank.

Why both? BM25 nails exact terms (policy codes, "Tier 1", numbers); dense vectors catch
paraphrases ("time off" vs "leave"). RRF merges the two ranked lists without having to
calibrate their very different score scales. The cross-encoder then re-scores the short list.
"""
from __future__ import annotations

import time
from typing import Literal, Optional

from services import query as query_mod
from schemas import ScoredChunk
from embeddings.models import Embedder, Reranker
from vector_store.store import IndexStore

Mode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
MODES: tuple[Mode, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")


class HybridRetriever:
    def __init__(self, store: IndexStore, embedder: Embedder, reranker: Optional[Reranker],
                 retrieve_k: int = 30, rerank_k: int = 20, rrf_k: int = 60):
        self.store, self.embedder, self.reranker = store, embedder, reranker
        self.retrieve_k, self.rerank_k, self.rrf_k = retrieve_k, rerank_k, rrf_k
        self._acronyms: dict[str, str] = {}
        self._vocab: dict[str, int] = {}
        self._acronyms_version = -1

    def expand(self, query: str) -> str:
        """Fix typos against the documents' own words, then spell out abbreviations
        ("decesion tree" -> "decision tree", "ML" -> "ML (machine learning)")."""
        if self._acronyms_version != self.store.version:
            texts = [c.text for c in self.store.chunks]
            self._acronyms = query_mod.learn_acronyms(texts)
            self._vocab = query_mod.build_vocab(texts)
            self._acronyms_version = self.store.version
        return query_mod.expand(query_mod.correct_spelling(query, self._vocab), self._acronyms)

    def search(self, query: str, k: int = 10, mode: Mode = "hybrid_rerank",
               doc_ids: Optional[set[str]] = None, timings: Optional[dict] = None) -> list[ScoredChunk]:
        timings = timings if timings is not None else {}
        t0 = time.perf_counter()
        query = self.expand(query)
        with self.store.lock:
            chunks = self.store.chunks
            bm25 = self.store.bm25_search(query, self.retrieve_k, doc_ids) if mode != "dense" else []
            dense = []
            if mode != "bm25":
                qvec = self.embedder.embed_query(query)
                dense = self.store.dense_search(qvec, self.retrieve_k, doc_ids)
        timings["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        if mode == "bm25":
            return [ScoredChunk(chunks[i], s, bm25_rank=r + 1, fused_score=s) for r, (i, s) in enumerate(bm25[:k])]
        if mode == "dense":
            return [ScoredChunk(chunks[i], s, dense_rank=r + 1, fused_score=s) for r, (i, s) in enumerate(dense[:k])]

        fused: dict[int, ScoredChunk] = {}
        for rank, (i, _) in enumerate(bm25):
            sc = fused.setdefault(i, ScoredChunk(chunks[i], 0.0))
            sc.bm25_rank = rank + 1
            sc.fused_score += 1.0 / (self.rrf_k + rank + 1)
        for rank, (i, _) in enumerate(dense):
            sc = fused.setdefault(i, ScoredChunk(chunks[i], 0.0))
            sc.dense_rank = rank + 1
            sc.fused_score += 1.0 / (self.rrf_k + rank + 1)
        ranked = sorted(fused.values(), key=lambda s: s.fused_score, reverse=True)
        for sc in ranked:
            sc.score = sc.fused_score
        if mode == "hybrid" or self.reranker is None:
            return ranked[:k]

        t1 = time.perf_counter()
        pool = ranked[: self.rerank_k]
        scores = self.reranker.score(query, [sc.chunk.embed_text for sc in pool])
        for sc, s in zip(pool, scores):
            sc.rerank_score = float(s)
            sc.score = float(s)
        pool.sort(key=lambda s: s.score, reverse=True)
        timings["rerank_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        return pool[:k]
