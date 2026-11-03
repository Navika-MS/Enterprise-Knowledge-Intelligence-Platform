# Evaluation moved to the terminal + upload speed (2026-10-25)

## 1. Root causes

**Evaluation took ~30 minutes because of the work it did, not because of a bug.**
- It never started on its own. It only ran when you clicked a button on the Evaluation tab, which called `POST /api/eval/run`. Startup and uploads did not trigger it.
- The models were loaded once and the documents were not re-embedded for each question.
- The time comes from the question set. The "full" run sent all **55 questions** through the LLM one after another, then made **one more LLM call per answer** for the grounding judge (48 calls).
  - With your measured latency on the i5 (63 s per answer, 12.4 s of it in the old bge reranker), the answers alone add up to well over 30 minutes.
  - The retrieval ablation also reranked all 48 questions again with that reranker: 48 × 12.4 s ≈ 10 minutes.
- There was no small mode for everyday checks, and the work ran inside the web server.

**Uploads were slow for two measured reasons.**
- *Table finding.* pdfplumber's table finder ran on **every page**. On a 60-page text PDF that took **8.4 s of the 9.0 s** spent reading. It now runs only on pages that have ruling lines. This finder can only detect tables with lines, so it finds the same tables as before.
- *Embedding.* Turning the text into vectors with bge-base on a CPU takes about **97% of the upload time** now. On a 4-core CPU it handles about 1,100–1,300 tokens per second.
- The upload request itself returns at once: indexing already ran in the background.
- The reranker and the LLM are never loaded during an upload.
- OCR already ran only on pages that have no text layer.

## 2. Files

| Created | Modified |
|---|---|
| `evaluate.py`, `scripts/profile_speed.py`, `CHANGES.md` | `main.py`, `config.py`, `schemas.py`, `services/pipeline.py`, `services/llm.py`, `ingestion/extract.py`, `evaluation/runner.py`, `evaluation/judge.py`, `static/index.html`, `static/app.js`, `static/style.css`, `tests/test_api.py`, `README.md`, `.vscode/launch.json`, `.gitignore` |

Nothing was deleted from the evaluation dataset or the metrics.

## 3. What changed

**Web app**
- The Evaluation tab is gone, along with its JavaScript and CSS and the three `/api/eval/*` endpoints.
- `main.py` no longer imports the evaluation code.
- Uploading, asking, citations, the page viewer, `/api/health` and every other endpoint are unchanged.

**`evaluate.py`** is the single evaluation command. It reuses `evaluation/runner.py`; the old `python -m evaluation.runner` entry point was removed.
- *Quick mode:* retrieval on 16 questions (2 per category), LLM answers on 9 (1 per category), deterministic checks only, no LLM judge.
- *Full mode:* all 55 questions, the 4-mode retrieval ablation, and the LLM judge.
- *Terminal output:* each question as it runs with i/N, the metrics, latency (mean, p50, p90, p95, max), which checks ran or were skipped, the time per stage, and every failed case with its reason.
- *Reports:* written to `data/eval_results/`.
- *Its own index:* it keeps a separate index in `data/eval_workspace`. Your app documents are untouched, and a PDF is re-indexed only when the file or the ingestion settings change.
- *LLM checks:* it confirms Ollama is available before answering. If it isn't, it runs retrieval only and says so.
- *Errors:* a question that errors is recorded and the run continues.
- *Timeout:* LLM calls have a timeout (`LLM_TIMEOUT_S`, default 300).
- *Judge input:* the judge now gets exactly the trimmed sources the LLM read. Its input is capped so it fits the 2048-token context.

**Uploads**
- Table finding only on pages with ruling lines (see above).
- Each upload records the time of every stage: hash and copy, tables, text, page OCR, chart OCR, chunking, embedding and indexing. These are logged, shown on the upload card, and shown as a tooltip on the "Indexed in" column.
- Uploading the same file again with the same settings is skipped instead of being embedded again.
- A double-click or retry while an upload is still running reuses the running job.
- Identical chunk texts are embedded only once.
- The embedding batch size is now 16 (measured faster than 32).
- A failed upload says that nothing was added and that the file can be uploaded again.
- A document becomes searchable only after every stage has succeeded (one atomic add, as before).

**`scripts/profile_speed.py`** prints real numbers for your machine:
- the time to load each model
- every upload stage, including embedding chunks per second
- for each question: retrieval, rerank, first token, total, and Ollama's model load time, prompt tokens per second and answer tokens per second

## 4–6. Commands (from the folder that contains `main.py`)

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn main:app                                   # the app: http://localhost:8000
python evaluate.py --mode quick                    # quick evaluation
python evaluate.py --mode full                     # full evaluation
python evaluate.py --mode quick --retrieval-only   # no LLM needed
python scripts\profile_speed.py --pdf "C:\path\to\ml_notes.pdf" --question "What is a decision tree?"
```

## 7. Measured (cloud sandbox, 4 CPU threads; not your i5)

The sandbox cannot download models or run Ollama. So the model numbers below come from models with the **same architecture and size** as the real ones but random weights. The compute cost is the same.

| What | Before | After |
|---|---|---|
| 60-page text PDF, full upload (bge-base-sized embedder) | 61.8 s (reading 9.0, embedding 52.7) | **41.5 s** (reading 1.0, embedding 40.4) |
| Reading only, the same PDF | 8.0 s | 1.2 s |
| Scanned 2-page memo (4.4 MB), reading + OCR | 3.7 s | 3.6 s (OCR is needed, so unchanged) |
| Rerank one question, bge-reranker-base vs MiniLM (15 passages × 512 tokens) | ~6 s | ~0.9 s |
| `evaluate.py --mode quick`, stand-in models (measures the evaluation's own overhead only) | – | 6.2 s first run (indexing), 0.2 s after (index reused) |

**Not measured:** real LLM answer times and the real quick and full runtimes on your laptop.
- Quick mode makes about 8 LLM calls, so expect roughly: model load + ~15 s of retrieval + 8 × your seconds per answer.
- Run `profile_speed.py` to get the per-answer number.

## 8. Tests

- **29 passed, 0 failed.** These use stand-in models.
- New tests check:
  - there are no evaluation endpoints and no tab
  - quick and full report their question counts and checks
  - the CLI uses its own index and reuses it
  - re-uploads are skipped and duplicate jobs are shared
  - stage timings are recorded
- A browser check confirmed:
  - the page has only Ask and Documents
  - the progress bar and "Ready to ask" appear
  - a second upload of the same file shows "already indexed, nothing redone"
  - a document is not listed before it is ready
- **Not run here:** the real models, Ollama, and the timings on your i5.

## 9. Limitations and trade-offs

- Embedding is still most of the upload time. The real ways to shorten it cost something:
  - `EMBED_MODEL=BAAI/bge-small-en-v1.5`: about 3x faster, slightly lower retrieval quality. It needs a re-index.
  - ONNX/int8: not done.
- Quick mode is a smoke test. Its 9 answered questions are too few for fine-grained comparisons, so use full mode for those.
- The MiniLM reranker (from the previous change) has not had its abstention threshold re-tuned on real models. Run the evaluation and compare `false_abstention_rate` and `correct_abstention_rate`.
- PDFs uploaded before this change have no settings fingerprint. They are re-indexed once if uploaded again.
