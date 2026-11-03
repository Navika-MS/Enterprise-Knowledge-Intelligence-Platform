# DocIntel: ask your PDFs, get answers with evidence

Ask questions about PDFs (policies, financial reports, procedures) in plain English. Every answer:

- cites the **document and page** for each fact, and shows that evidence **highlighted on the page**
- keeps **table** rows, columns and units, reads **charts** and **scanned pages** (OCR)
- does **calculations in Python** (the LLM only picks the numbers, and each number is checked against its source)
- shows **conflicting sources** side by side
- says **"I could not find sufficient evidence"** instead of guessing

A separate **evaluation command** (run from the terminal, not part of the web app) measures retrieval quality
(Precision@K, Recall@K, MRR, NDCG), grounding, citations, completeness, numbers, abstention and latency on
55 labelled questions.

Everything runs on your laptop for free: FastAPI + Ollama (`qwen2.5:3b`) + open-source models. No Docker, no Node,
no paid API.

<!-- Demo GIF: record the app with ScreenToGif, save as demo.gif in this folder and uncomment:
![demo](demo.gif) -->

---

## Project structure

```
docintel/                  ← open THIS folder in VS Code (the one that contains main.py)
├── main.py                FastAPI app: API routes + serves the web page
├── config.py              all settings (models, thresholds, folders)
├── schemas.py             data classes: Element, Chunk, ScoredChunk, DocumentInfo
├── ingestion/             PDF → text, tables, figures, OCR
│   ├── extract.py           reads each page in order, tracks section headings, finds tables/figures
│   ├── tables.py            tables → markdown (header row kept)
│   └── ocr.py               Tesseract for scanned pages + chart label/value reading
├── chunking/
│   └── chunker.py           structure-aware chunks (never crosses a page/section; tables kept whole)
├── embeddings/
│   └── models.py            bge-base embeddings + MiniLM cross-encoder reranker
├── vector_store/
│   └── store.py             FAISS (vectors) + BM25 (keywords) + saving/loading the index
├── services/
│   ├── pipeline.py          ingestion jobs, wires everything together
│   ├── retriever.py         hybrid search: BM25 + FAISS → RRF fusion → rerank
│   ├── answer.py            question → evidence → abstain? → maths → conflicts → LLM → checks
│   ├── llm.py               Ollama client (streaming)
│   ├── prompts.py           the grounding prompt
│   ├── calculator.py        safe Python arithmetic with source-checked operands
│   ├── conflicts.py         finds sources that disagree
│   └── numbers.py           number parsing helpers
├── evaluation/
│   ├── metrics.py           P@K, R@K, MRR, NDCG, completeness, numeric checks
│   ├── judge.py             LLM-as-judge for grounding
│   └── runner.py            scores retrieval + answers (used by evaluate.py)
├── evaluate.py            THE evaluation command: python evaluate.py --mode quick | full
├── static/                web page (plain HTML, CSS and JavaScript): upload, ask, citations
├── data/
│   ├── samples/             4 sample PDFs (indexed automatically on first start)
│   ├── eval_dataset.json    labelled questions
│   ├── index/               created at runtime: FAISS vectors, BM25 data, chunks
│   ├── documents/           created at runtime: uploaded PDFs
│   ├── eval_workspace/      created by evaluate.py: its own index (your app documents are untouched)
│   └── eval_results/        created by evaluate.py: report_quick.md, report_full.md, *_latest.json
├── tests/                 29 tests (run offline, no models needed)
├── scripts/               profile_speed.py (timing on your machine); regenerate sample PDFs / test set
├── run.ps1                start the app
└── requirements.txt
```

---

## Setup on Windows (one time, about 30 minutes)

Disk space needed: about **6 GB** (Python packages ~2.5 GB, retrieval models ~1.5 GB, LLM ~2 GB).

### 1. Install the tools

| Tool | Download | Important |
|---|---|---|
| **Python 3.12** | https://www.python.org/downloads/windows/ (64-bit installer) | tick **"Add python.exe to PATH"** |
| **Ollama** | https://ollama.com/download | runs in the background after install |
| **Tesseract OCR** | https://github.com/UB-Mannheim/tesseract/wiki | default folder `C:\Program Files\Tesseract-OCR` |
| **VS Code** (you have it) | | install the **Python** extension |

Add Tesseract to PATH (run once in PowerShell, then **open a new PowerShell**):

```powershell
$u = [Environment]::GetEnvironmentVariable("Path", "User")
[Environment]::SetEnvironmentVariable("Path", "$u;C:\Program Files\Tesseract-OCR", "User")
```

Check everything (in a new PowerShell):

```powershell
py -3.12 --version      # Python 3.12.x   (if this fails, Python 3.12 is not installed)
ollama --version
tesseract --version
```

> **Old Python problem?** Always create the venv with `py -3.12` (below). That picks Python 3.12 even if an
> older Python is first on your PATH.

### 2. Download the LLM (~1.9 GB)

```powershell
ollama pull qwen2.5:3b
```

### 3. Unzip the project (avoid the nested-folder problem)

Unzip so that **`main.py` is directly inside the folder**, e.g. `C:\docintel\main.py`.
If you end up with `C:\docintel\docintel\main.py`, use the inner folder. Avoid OneDrive folders.

**In VS Code: File → Open Folder → choose the folder that contains `main.py`.**

### 4. Create the virtual environment and install packages

Open the VS Code terminal (**Terminal → New Terminal**, it should be PowerShell) in that folder:

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned     # once; answer Y
.\.venv\Scripts\Activate.ps1                              # prompt now starts with (.venv)
python --version                                          # must say 3.12.x
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

In VS Code press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose the one in `.venv`.

---

## Run

In the VS Code terminal, in the folder with `main.py`, with `(.venv)` active:

```powershell
uvicorn main:app
```

(or `.\run.ps1`, or press **F5** and pick "DocIntel (uvicorn)". Add `--reload` only while you are editing code:
it restarts the server, and reloads the models, every time you save a file.)

| Open | What |
|---|---|
| **http://localhost:8000** | the app |
| **http://localhost:8000/docs** | Swagger API docs (try every endpoint) |

**First start:** downloads the retrieval models (~1.5 GB, cached in `%USERPROFILE%\.cache\huggingface`), then
indexes the 4 sample PDFs. It's ready when the terminal prints `Ready: open http://localhost:8000`.

**Later starts take ~20 to 30 seconds:** the models are already downloaded and the index is saved in `data\index`,
so nothing is downloaded or re-indexed; the time is just loading the two models into memory.
Each PDF is processed only once, when you upload it.

**Don't want the sample PDFs?** Delete them on the **Documents** tab. They are only loaded on the very first start,
so they won't come back. (To never load them at all, put `PRELOAD_SAMPLES=false` in a `.env` file before the first
start.) The evaluation command indexes the samples in its own folder, so deleting them here doesn't affect it.

### Try these questions

| Question | Expected |
|---|---|
| What is the notice period for a Senior Manager (M2)? | **90 days**, cited employee handbook p.3 |
| By what percentage did Q4 revenue grow from FY2023 to FY2024? | "Computed in Python" box: (17.6 − 15.2) / 15.2 × 100 = **15.79 %** |
| What is the daily meal allowance for business travel? | "Sources disagree": $50 (handbook p.4) vs $60 (expense policy p.2) |
| According to the chart, how much was spent on hotels in FY2024? | **310** (USD thousands), read from the chart |
| How often must passwords be changed? | **every 90 days**, from the scanned memo (OCR) |
| What is the company's stock option vesting schedule? | "I could not find sufficient evidence…" |

Click a citation to see the page with the evidence highlighted. Upload your own PDFs on the **Documents** tab.

### How long does a PDF take to read?

Each PDF is read **once**, when you upload it. The upload returns immediately and the work runs in the
background; the card shows a progress bar with the stage ("Reading page 12/80", "Embedding chunks 48/125
(about 30 s left)"), then **Ready to ask** with an **Ask about this PDF →** button. A document only becomes
searchable after every stage has succeeded. You can keep asking about your other documents meanwhile.
Uploading the same file again (or double-clicking) does not redo the work: it is recognised by its content.

Measured on a 4-core cloud CPU (not your laptop; run `scripts/profile_speed.py` for your own numbers):

| Stage | Measured |
|---|---|
| Reading text + tables | 60-page text PDF: 1.2 s (was 8.0 s when every page went through the table finder) |
| OCR, only for scanned pages | about 1.7 s per scanned page |
| Embedding (the slowest part) | about 1,100 to 1,300 tokens/s with bge-base, so a 60-page text PDF takes ~35 to 40 s |
| Adding to the index | well under 1 s |

Hover over the "Indexed in" time on the Documents tab to see where the time went for each PDF.

Settings you can put in `.env` (delete `data\index` and `data\documents` after changing chunk or model settings):

| Setting | Default | Effect |
|---|---|---|
| `TABLE_ENGINE` | `fast` | `docling` = better on complex tables, much slower (`pip install docling` first) |
| `FIGURE_OCR` | `true` | `false` skips reading chart labels (saves a little time on chart-heavy PDFs) |
| `CHUNK_WORDS` | `300` | embedding time depends on the total amount of text, so this changes speed only a little |
| `EMBED_MODEL` | `BAAI/bge-base-en-v1.5` | `BAAI/bge-small-en-v1.5` embeds about 3x faster, slightly lower retrieval quality |

### How fast is an answer?

On a 4-core laptop CPU with no GPU, almost all of the time goes to the LLM: it reads the prompt
("LLM reading" under each answer), then writes about 6 to 10 words per second.

What keeps it fast: a small cross-encoder (MiniLM, about 1 s for 15 passages), only the top 3 chunks
trimmed to their relevant sentences go to the LLM, a 2048-token context, short answers, the system
prompt cached by Ollama, and the model loaded at startup with the same settings the questions use
(a settings mismatch makes Ollama reload the model, which used to add 10+ seconds).

| `.env` setting | Effect |
|---|---|
| `OLLAMA_MODEL=qwen2.5:1.5b` | about 2x faster answers, a bit weaker on multi-part questions (`ollama pull qwen2.5:1.5b` first) |
| `RERANK_MODEL=BAAI/bge-reranker-base` | slightly better ranking, ~10x slower rerank (~10 s on a laptop) |
| `CONTEXT_K=4`, `PROMPT_WORDS_PER_SOURCE=180` | more evidence for the LLM, slower first word |
| `ABSTAIN_THRESHOLD=0.05` | below this reranker score the app says "not enough evidence" without asking the LLM. Default: 0.02 for the MiniLM reranker, 0.15 for bge-reranker. Raise it if unrelated questions get answered, lower it if real questions are refused; check with `evaluate.py` (correct vs false abstention rate) |

Typos are fixed against the words in your PDFs before searching ("decesion tree" -> "decision tree"; words
that are spelled right are never changed). Questions that name a page ("content of pg 56", "what is on page 12")
are answered from that page directly (the page number shown in citations, i.e. the PDF's own page count).
Questions about a diagram are answered from the text around it, with a pointer to the page where the image is.
The app only refuses before asking the LLM when the reranker score is low *and* most of the question's key words
are not in the evidence. Abbreviations are spelled out before searching ("ML" also searches "machine learning"; "CART" is learned from
"Classification and Regression Tree (CART)" in your PDFs), and list questions ("list…", "types of…") get more of
each source.

Repeated questions are answered instantly from the cache.

### Evaluation (developer tool, run from the VS Code terminal)

The web app never runs the evaluation. Run it yourself when you change something, with the venv active, from the
folder that contains `main.py` (the app can stay running; Ollama must be running for answers):

```powershell
.\.venv\Scripts\Activate.ps1
python evaluate.py --mode quick                    # routine check (see below)
python evaluate.py --mode full                     # everything, takes long on a CPU
python evaluate.py --mode quick --retrieval-only   # no LLM: retrieval metrics only, about a minute
```

| | quick | full |
|---|---|---|
| Retrieval metrics (P@K, R@K, MRR, NDCG, 4 search modes) | 16 questions (2 per category) | all 48 answerable |
| Answers by the LLM + deterministic checks (citations, numbers, completeness, abstention, conflicts, calculations) | 9 questions (1 per category) | all 55 |
| Grounding | lexical check | LLM-as-judge (one extra LLM call per answer) |
| Rough time on a laptop CPU | a few minutes, almost all of it LLM answers | 30+ minutes |

The terminal shows each question as it runs, then the metrics, latency (mean, p50, p90, p95), which checks ran or
were skipped, the time per stage, and every failed case with the reason. Reports are saved to
`data\eval_results\report_quick.md` / `report_full.md` (open them in VS Code with `Ctrl+Shift+V`) plus
`quick_latest.json` / `full_latest.json` and a timestamped copy in `data\eval_results\runs\`.

The evaluation keeps its own index in `data\eval_workspace`, built from `data\samples` the first time and reused
after that; a PDF is only re-indexed if the file or the ingestion settings change (`--rebuild-index` forces it).
In VS Code you can also press F5 and pick **Evaluate (quick)** or **Evaluate (full)**.

**Any PDF, automatically:** give it the PDF and it evaluates only that PDF, with questions it generates from it:

```powershell
python evaluate.py --pdf "C:\path\to\ml_notes.pdf"                 # quick
python evaluate.py --pdf "C:\path\to\ml_notes.pdf" --mode full     # all generated questions + LLM judge
```

It finds sentences it can turn into questions: definitions ("Naive Bayes is a probabilistic classifier" ->
"What is Naive Bayes?"), facts with a number ("Claims must be submitted within ___ days"), and lists ("can be
classified into three types"), spread over the whole PDF, plus 3 off-topic questions the PDF cannot answer (the
app must refuse them). Each question is labelled with the sentence it came from, so all the usual metrics work.
If you already uploaded the same PDF in the app, its vectors are reused (no waiting for embedding again); if not,
it is indexed once into `data\eval_workspace\by_pdf\` and reused next time. The generated questions are saved
to `data\eval_results\generated\<name>_questions.json` and the report to `data\eval_results\report_quick_<name>.md`.
`--questions 20` generates more. Note: generated questions reuse the PDF's own wording, so they are easier than
real questions; for a harder test, edit that JSON (or write your own as below) and run it with `--dataset`.

**Your own questions:** `data\ml_notes_eval.json` is a ready example with 17 questions about `ml_notes.pdf`
(14 answerable, 3 the notes cannot answer). Put the PDF in its own folder and run:

```powershell
python evaluate.py --mode full --dataset data\ml_notes_eval.json --docs C:\path\to\folder_with_ml_notes
```

To write your own, copy that file and change the questions. Each question needs:
- `relevant`: where the answer is, as `{"doc": "file.pdf", "contains": "a short phrase copied from that page"}`
  (or `{"doc": "file.pdf", "page": 17}`). A phrase is safer than a page number: it keeps working if page
  numbers or chunk sizes change. If a phrase is not found, the run lists it under failed cases as `label_not_found`.
- `key_points`: short phrases a complete answer must contain; `expected_numbers`: numbers it must contain.
- `"answerable": false` and `"relevant": []` for questions the documents cannot answer (tests abstention).

### Measure speed on your machine

```powershell
python scripts\profile_speed.py --pdf "C:\path\to\ml_notes.pdf" --question "What is a decision tree?"
```

Prints model load times, every upload stage (tables, text, OCR, charts, chunking, embedding chunks/s, indexing)
and, per question, retrieval, rerank, first token and total, plus Ollama's own numbers (model load time, prompt
tokens per second, answer tokens per second). It uses a temporary index, so your documents are not touched.

### Tests

```powershell
pytest -q        # 29 tests, run in seconds, no models needed
```

---

## How it works (for interviews)

```
UPLOAD   PDF → PyMuPDF text (+ headings) · pdfplumber tables → markdown · Tesseract OCR for scans
             · chart OCR with label/value alignment → structure-aware chunks (page, section, type kept)
             → bge-base embeddings in FAISS  +  BM25 keyword index

ASK      question → (split multi-part questions) → BM25 top-30 + FAISS top-30 → Reciprocal Rank Fusion
             → cross-encoder scores top-15 → best score < 0.15?  → "not enough evidence" (no LLM call)
             → maths needed? LLM extracts operands as JSON → Python computes + checks each operand in its source
             → conflict detector (same topic, same unit, different value, different source)
             → top 3 chunks, trimmed to their most relevant ~120 words
             → qwen2.5:3b answers ONLY from numbered sources, citing [S1]…
             → checks: citations exist, every number in the answer appears in the evidence
```

| Decision | Why |
|---|---|
| BM25 **and** vectors | vectors understand paraphrases ("time off" ≈ "leave"); BM25 catches exact terms ("M2", "Tier 1", "$25") |
| RRF fusion | merges two ranked lists using ranks only, so the different score scales don't matter |
| Cross-encoder reranker | reads question + passage together: far more precise; its 0..1 score drives abstention |
| Chunks never cross pages/sections; tables whole | citations stay exact; a table row is meaningless without its header |
| Abstain before calling the LLM | fastest and strongest defence against made-up answers |
| Python does the maths | small LLMs make arithmetic mistakes; every operand is traced to its source |
| Page-level evaluation labels | stay valid when you change chunk sizes, so you can compare settings fairly |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'config'` / `'main'` | You're in the wrong folder. `cd` to the folder that contains `main.py`. |
| `uvicorn` is not recognized | Activate the venv: `.\.venv\Scripts\Activate.ps1` (look for `(.venv)`). |
| `running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer Y. |
| pip errors about Python version / no matching distribution | Your venv uses old Python. Delete `.venv`, recreate it with `py -3.12 -m venv .venv`. |
| Yellow bar "Ollama is not ready" | Start **Ollama** from the Start menu; check `ollama list` shows `qwen2.5:3b`. |
| Scanned PDFs have no text | `tesseract --version` fails → redo the PATH step and open a new terminal. |
| Port 8000 busy | `uvicorn main:app --port 8001` |
| Start fresh | stop the app, delete `data\index` and `data\documents`, start again |
