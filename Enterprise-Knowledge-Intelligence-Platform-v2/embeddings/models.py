"""Embedding model (bi-encoder) and reranker (cross-encoder), loaded lazily once per process."""
from __future__ import annotations

import logging
import threading
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class Embedder(Protocol):
    dim: int
    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> np.ndarray: ...


class STEmbedder:
    """Sentence-Transformers bi-encoder. Vectors are L2-normalised, so inner product = cosine."""

    def __init__(self, model_name: str, query_prefix: str = ""):
        from sentence_transformers import SentenceTransformer
        log.info("Loading embedding model %s", model_name)
        self.model = SentenceTransformer(model_name, device="cpu")
        self.query_prefix = query_prefix
        self.dim = self.model.get_sentence_embedding_dimension()
        self._lock = threading.Lock()

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            return self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False).astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        with self._lock:
            return self.model.encode([self.query_prefix + text], normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False).astype("float32")[0]


class CrossEncoderReranker:
    """bge-reranker reads (query, passage) together, which is far more precise than
    comparing two separate vectors. Raw logits are mapped to 0..1 with a sigmoid so a single
    abstention threshold is meaningful across questions."""

    def __init__(self, model_name: str, max_length: int = 512):
        import torch
        from sentence_transformers import CrossEncoder
        log.info("Loading reranker %s", model_name)
        self.model = CrossEncoder(model_name, max_length=max_length, device="cpu")
        self._identity = torch.nn.Identity()
        self._lock = threading.Lock()

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0)
        with self._lock:
            logits = self.model.predict([(query, p) for p in passages], batch_size=16,
                                        activation_fn=self._identity, show_progress_bar=False)
        return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype="float64")))
