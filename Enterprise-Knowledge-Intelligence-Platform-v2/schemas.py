"""Core data types shared by ingestion, retrieval, generation and evaluation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

ContentType = Literal["text", "table", "figure", "ocr", "formula"]
BBox = tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points, top-left origin


@dataclass
class Element:
    """One piece of content pulled out of a page before chunking."""
    page: int                      # 1-based
    type: ContentType
    text: str
    section: str = ""
    bbox: Optional[BBox] = None


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_name: str
    page: int
    content_type: ContentType
    text: str
    section: str = ""
    bbox: Optional[BBox] = None

    @property
    def embed_text(self) -> str:
        # A short contextual header makes chunks easier to match ("expense policy / meals")
        header = f"{self.doc_name} | {self.section}" if self.section else self.doc_name
        return f"{header}\n{self.text}"

    @property
    def citation(self) -> str:
        return f"[{self.doc_name}, p.{self.page}]"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        d = dict(d)
        if d.get("bbox") is not None:
            d["bbox"] = tuple(d["bbox"])
        return cls(**d)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float                   # final score used for ranking (reranker probability when reranked)
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    fused_score: float = 0.0
    rerank_score: Optional[float] = None

    def to_dict(self) -> dict:
        d = self.chunk.to_dict()
        d.update(score=round(self.score, 4), bm25_rank=self.bm25_rank, dense_rank=self.dense_rank,
                 fused_score=round(self.fused_score, 5),
                 rerank_score=None if self.rerank_score is None else round(self.rerank_score, 4))
        return d


@dataclass
class DocumentInfo:
    doc_id: str
    name: str
    pages: int
    chunks: int
    content_types: dict = field(default_factory=dict)
    ingest_seconds: float = 0.0
    warnings: list = field(default_factory=list)
    stage_seconds: dict = field(default_factory=dict)   # where the ingestion time went
    fingerprint: str = ""                                # ingestion settings used (re-index only if changed)
