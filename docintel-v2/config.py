"""All settings in one place. Change them here, or override any of them with an
environment variable / a .env file next to main.py (e.g. OLLAMA_MODEL=qwen2.5:7b)."""
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent   # the folder that contains main.py


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # --- folders (all inside data/) ---
    data_dir: Path = BASE_DIR / "data"
    samples_dir: Path = BASE_DIR / "data" / "samples"
    preload_samples: bool = True          # index data/samples on the FIRST start only (set False to never load them)

    # --- local LLM through Ollama ---
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_keep_alive: str = "30m"        # keep the model in RAM between questions (no reload delay)
    ollama_num_ctx: int = 2048           # prompt + answer budget; smaller = faster on a CPU
    ollama_num_thread: int = 0            # CPU threads for the LLM; 0 = all physical cores
    llm_temperature: float = 0.1
    llm_max_tokens: int = 350             # cap on answer length (a short cited answer is ~80-150 tokens)
    llm_timeout_s: int = 300              # give up on an LLM call that sends nothing for this long

    # --- retrieval models (downloaded once from Hugging Face, ~1.5 GB) ---
    embed_model: str = "BAAI/bge-base-en-v1.5"
    # MiniLM cross-encoder: ~10x faster than BAAI/bge-reranker-base on a CPU (set RERANK_MODEL to use bge)
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_max_length: int = 512
    # bge models expect this prefix on queries (not on passages)
    embed_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # --- ingestion ---
    # "fast"    = pdfplumber, run only on pages that have ruling lines (default, seconds per PDF)
    # "docling" = IBM Docling table model: better on complex tables, much slower (pip install docling)
    table_engine: str = "fast"
    ocr_enabled: bool = True              # OCR runs only on pages with no text layer (scans)
    ocr_min_chars: int = 40               # a page with less text than this is treated as scanned
    figure_ocr: bool = True               # read chart labels/values with OCR (only on detected charts)
    chunk_words: int = 300                # ~400 tokens: fits the 512-token limit of bge, fewer chunks to embed
    chunk_overlap_words: int = 50
    embed_batch_size: int = 16            # chunks per embedding batch (16 measured faster than 32 on a 4-core CPU)
    torch_threads: int = 0                # CPU threads for the models; 0 = all physical cores
    max_table_rows_per_chunk: int = 25
    max_upload_mb: int = 100

    # --- retrieval / answering ---
    retrieve_k: int = 30                  # candidates from each of BM25 and FAISS
    rerank_k: int = 15                    # fused candidates sent to the cross-encoder
    context_k: int = 3                    # chunks sent to the LLM
    prompt_words_per_source: int = 120    # each chunk is trimmed to its most relevant ~120 words for the LLM
    min_context_score: float = 0.05       # drop reranked chunks below this score from the context
    # Top reranker score (0..1) below which we answer "not found" without calling the LLM.
    # Empty = picked for the reranker: 0.15 for bge-reranker, 0.02 for MiniLM (its scores are spread
    # differently: broad but relevant questions often score 0.03-0.15). The LLM still declines when the
    # evidence does not answer the question, so this only filters clearly unrelated questions.
    abstain_threshold: Optional[float] = None
    rrf_k: int = 60
    cache_size: int = 256

    # --- evaluation (developer tool: python evaluate.py, never run by the web app) ---
    eval_dataset: Path = BASE_DIR / "data" / "eval_dataset.json"
    eval_results_dir: Path = BASE_DIR / "data" / "eval_results"
    judge_enabled: bool = True            # full mode: use the LLM as a grounding judge
    eval_docs_dir: Path = BASE_DIR / "data" / "samples"          # PDFs the evaluation questions are about
    eval_workspace: Path = BASE_DIR / "data" / "eval_workspace"  # separate index, so the app's documents are untouched

    @model_validator(mode="after")
    def _defaults_for_models(self):
        if self.abstain_threshold is None:
            self.abstain_threshold = 0.15 if "bge-reranker" in self.rerank_model.lower() else 0.02
        return self

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def docs_dir(self) -> Path:
        return self.data_dir / "documents"


@lru_cache
def get_settings() -> Settings:
    return Settings()
