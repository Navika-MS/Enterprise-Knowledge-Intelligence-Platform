**Evidence-Grounded PDF Question Answering (RAG)**

A fully local Retrieval-Augmented Generation system that turns PDFs into a searchable knowledge base and answers questions with page citations. If the documents don't support an answer, it refuses instead of guessing. It runs entirely on a CPU laptop, with no cloud APIs.

> **Versions:** the original folder is v1. **`Enterprise-Knowledge-Intelligence-Platform-v2/` is the current version**, with hybrid retrieval, reranking, cited answers, OCR and an evaluation pipeline.

## Features
- **PDF ingestion:** text with PyMuPDF, tables with pdfplumber, and scanned pages and charts with Tesseract OCR. Runs in background jobs, with hash-based deduplication.
- **Hybrid retrieval:** BM25 keyword search plus FAISS dense search (`BAAI/bge-base-en-v1.5`), fused with Reciprocal Rank Fusion.
- **Reranking:** cross-encoder `ms-marco-MiniLM-L-6-v2`.
- **Grounded answers:** Qwen2.5-3B via Ollama, with page citations on every claim.
- **Abstention:** refuses questions the evidence doesn't cover.
- **Evaluation pipeline:** retrieval, citation, grounding, numerical, abstention and latency metrics, plus failure analysis.
- **Simple UI:** a plain HTML frontend, plus a FastAPI Swagger UI at `/docs`.
## Screenshots
![Cited answer and refusal](Enterprise-Knowledge-Intelligence-Platform-v2/docs/answer.PNG)
![Evidence highlighted on the PDF page](Enterprise-Knowledge-Intelligence-Platform-v2/docs/evidance.PNG)

## Architecture
```
PDF ─► Extract (PyMuPDF / pdfplumber / Tesseract) ─► Chunk (300 words)
    ─► Embed (bge-base) ─► FAISS index + BM25 index

Question ─► BM25 + Dense ─► RRF fusion (top 30) ─► Cross-encoder rerank (top 15)
         ─► Top 3 chunks ─► Qwen2.5-3B (Ollama) ─► Answer with [page] citations
                                                    or refusal if evidence is weak
```

## Project structure
```
Enterprise-Knowledge-Intelligence-Platform-v2/
├── ingestion/      # PDF text, table and OCR extraction
├── chunking/       # splitting pages into chunks
├── embeddings/     # sentence-transformer embeddings
├── vector_store/   # FAISS + BM25 indexes
├── services/       # retriever, reranker, prompts, answer generation
├── evaluation/     # metrics, runner, test-set tools
├── data/           # test sets and eval results
├── evaluate.py     # evaluation entry point
└── config.py       # all tunable parameters
```

## Evaluation
Run on a 120-page machine learning notes PDF with a **custom 60-question test set** (48 answerable, 12 out-of-scope) covering definitions, comparisons, explanations, lists, tables, diagrams, calculations, page lookups and typo queries.

**Retrieval (page-level, 48 questions)**

| Mode | R@5 | MRR | NDCG@5 | R@1 | p50 latency |
|---|---|---|---|---|---|
| BM25 | 0.896 | 0.695 | 0.736 | 0.531 | 1.4 ms |
| Dense | 0.906 | 0.758 | 0.783 | 0.625 | 62 ms |
| Hybrid (RRF) | 0.906 | 0.719 | 0.756 | 0.521 | 60 ms |
| Hybrid + rerank | 0.875 | 0.756 | 0.772 | 0.604 | 1.9 s |

**Answers (60 questions)**

| Metric | Value |
|---|---|
| Citation validity | 0.955 |
| Numerical accuracy | 0.929 |
| Grounding (lexical) | 0.766 |
| Completeness | 0.721 |
| Correct refusal of out-of-scope questions | 1.000 (12/12) |
| False refusals | 0.083 (4/48) |

**What I learned**
- Reranking improved ranking (MRR 0.72 to 0.76 over hybrid) but didn't improve recall, and dense search alone did as well on this document. Measuring each mode separately showed that.
- Weak spots: page-number lookups ("what is on page 56?") and multi-page comparisons. Both are next on the roadmap.
- Latency is dominated by CPU generation (about 28 s median). Retrieval plus reranking takes about 1.8 s.

## Run locally (Windows)
**Requirements:** Python 3.12, [Ollama](https://ollama.com), and [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki).

```
cd Enterprise-Knowledge-Intelligence-Platform-v2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen2.5:3b
uvicorn main:app --reload
```
Open http://127.0.0.1:8000/docs, upload a PDF and ask questions.

**Run the evaluation:**
```
python evaluate.py --mode full --no-judge --dataset data\ml_notes_test_set.json --docs <folder-with-your-pdf>
```

## Tech stack
Python · FastAPI · FAISS · rank-bm25 · Sentence-Transformers · PyTorch · PyMuPDF · pdfplumber · Tesseract · Ollama · Qwen2.5-3B · HTML/CSS/JS

## Roadmap
- Page-aware retrieval for "page N" questions
- Multi-chunk context for comparison questions
- Lower the false-refusal rate by tuning the abstention threshold
- GPU or quantized model for faster answers

