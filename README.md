# Contract Analysis & Extraction Engine

A local, single-user legal contract analysis workstation that extracts **15 canonical contract fields** (5 core fields + 10 high-value clauses) from PDFs with **verbatim quote provenance**, **page/character offsets**, **deterministic verification & review gating**, **isolated human accept/correct storage**, **PDF quote highlighting**, and **semantic contract comparison**.

> **Screenshot**
>
> <!-- Replace with a captured Extraction Studio screenshot, e.g. docs/screenshot.png -->
> _[Screenshot placeholder — Extraction Studio showing PDF highlight view, extracted fields, and review status]_

---

## What It Does

- **Structure-aware ingestion & profiling (`src/ingestion/`):** SHA-256 identity, per-page digital/scanned/blank classification, layout/table extraction, header/footer stripping, conditional OCR hook (`ocr_unavailable` flagged explicitly when Tesseract is absent), and PDF guardrails (`<= 25 MB`, `<= 200` pages, rejects encrypted/corrupt/fully scanned PDFs).
- **Single-pass 15-field extraction (`src/pipeline/analysis.py`):** Token-budgeted, structure-aware chunking (`12K` tokens / `36K` chars on Gemini; `3.5K` / `11K` on Groq), one `ChunkFieldExtraction` pass per chunk with untrusted-data prompt framing, deterministic merge (multi-span `parties` & clauses; conflict raised only on single-value fields), SQLite chunk caching, and daily-limit stop/resume.
- **Deterministic evidence verification & review gate (`src/pipeline/validator.py`):** Verifies quotes strictly by `exact` or whitespace-normalized match (fuzzy matches **always** route to review), checks value support and derived dates, assigns confidence bands deterministically (never from model scores), and enforces `AUTO_ACCEPT_RULES.md v2.0.0` (`parties` and all 10 clauses always require human review).
- **Review UI & exports (`app.py`, `src/review_store.py`, `src/ui/`):** Extraction Studio with PDF page viewer and explicit `full` / `partial` / `none` highlight status, human accept/correct decisions stored in `.cache/review_decisions.sqlite3` (separate from LLM cache), JSON/CSV exports carrying all version tags, and three-stage semantic contract comparison (`src/pipeline/comparison.py`).

---

## Pipeline Diagram

```mermaid
flowchart LR
    A[PDF Upload] --> B[Guardrails & Profiler<br/>SHA-256, digital/scanned]
    B --> C[Parser & Normalizer<br/>pages, tables, OCR flag]
    C --> D[Structure Detector<br/>sections, hierarchy]
    D --> E[Token-Budgeted Chunker<br/>12K Gemini / 3.5K Groq]
    E --> F[Single-Pass 15-Field LLM<br/>SQLite chunk cache + resume]
    F --> G[Deterministic Merge<br/>multi-span & conflicts]
    G --> H[Validator & Review Gate<br/>exact/norm quote + value support]
    H --> I[Streamlit UI<br/>PDF highlights, ReviewStore, export]
```

---

## Setup

### Prerequisites
- Python 3.9+ (tested on Python 3.14)
- A [Google Gemini API key](https://aistudio.google.com/) and/or [Groq API key](https://console.groq.com/)
- *(Optional)* Tesseract OCR + `tessdata` for scanned pages (without it, scanned/hybrid pages are flagged `ocr_unavailable` and marked `PARTIALLY_COMPLETED`).

### Install & Configure

```bash
git clone https://github.com/AdiAce4u/Contract-Analysis-Extraction-Engine.git
cd Contract-Analysis-Extraction-Engine

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env            # Add GEMINI_API_KEY and/or GROQ_API_KEY
```

> **Deployment scope & API key guarantee:** This application is **single-user and intended for local use** with backend `.env` API keys (`GEMINI_API_KEY` / `GROQ_API_KEY`). Keys are never rendered in the UI, logged, cached, or exported. One backend key serving a single local user satisfies key isolation **only in single-user local mode**; multi-user hosting requires per-user keys.

### Run & Test

```bash
# Launch the Streamlit workbench (http://localhost:8501)
streamlit run app.py

# Run the unit/integration test suite (stdlib unittest)
python -B -W error::FutureWarning -m unittest discover -s tests -v
```

---

## Locked Held-Out Test Results (`n = 102` Official CUAD Test PDFs)

Evaluated once on commit **`aacd60e`** (`aacd60e44083f66ff964a5aaa34518c2e23402d0`) with zero code changes during execution. Full report: [eval/results/final_test_report.md](eval/results/final_test_report.md).

- **Frozen versions:** `gemini-3.5-flash-lite`, `PROMPT=3.1.0`, `SCHEMA=3.1.0`, `PARSER=2.1.1`, `CHUNKER=2.1.0`, `MATCHING_RULES=1.2.0`, `AUTO_ACCEPT_RULES=2.0.0`, `eval/splits.json v2.0.0`.
- **Grounded quote definition:** Primary = exact or whitespace-normalized match against the **PDF's extracted text**; Secondary = exact or whitespace-normalized match against canonical **`CUAD_v1.json` text**. **Fuzzy matches do not count.**

| Metric | Baseline (parsed PDF text) | Production Pipeline (PDF) |
|---|---:|---:|
| Docs attempted / scored | `102 / 101` | `102 / 101` |
| Status counts | `101 COMPLETED, 1 FAILED` | `98 COMPLETED, 3 PARTIALLY_COMPLETED, 1 FAILED` |
| Macro Presence F1 (15) | `0.8726` | **`0.8805`** |
| Core-5 / Clause-10 Presence F1 | `0.9495` / `0.8341` | `0.9472` / **`0.8471`** |
| Micro Presence P / R / F1 | `0.9234 / 0.9066 / 0.9149` | `0.9014 / 0.9248 / 0.9129` |
| **Primary Grounded Quote Rate (PDF, no fuzzy)** | `94.91%` (`1,007/1,061`) | **`97.25%`** (`1,025/1,054`) |
| Secondary Grounded Quote Rate (CUAD, no fuzzy) | `92.08%` (`977/1,061`) | `94.50%` (`996/1,054`) |
| Core Value Exact Accuracy (micro `TP/gold+`) | `0.6206` (`229/369`) | **`0.7561`** (`279/369`) |
| Core Value P / R / F1 (micro) | `0.5613 / 0.6206 / 0.5894` | **`0.6739 / 0.7561 / 0.7126`** |
| `parties` entity-level F1 (`P / R`) | `0.5114` (`0.4932 / 0.5309`) | **`0.7687`** (`0.7701 / 0.7673`) |
| Whole-doc: all 4 single-value core exact | `24/102` (`23.53%`) | **`34/102`** (`33.33%`) |
| Whole-doc: all 15 presence exact | `33/102` (`32.35%`) | `29/102` (`28.43%`) |
| PDF highlights (`full / partial / none`) | — | `996 (94.50%) / 38 (3.61%) / 20 (1.90%)` |
| Validator page accuracy | — | **`1,006 / 1,006` (`100.00%`)** |
| Auto-accept gate (`core`, `n=505`) | — | `236` (`46.73%`), `19/220` errors (**`8.64%`**), `16` unscorable |
| Auto-accept gate (`clause`, `n=1,010`) | — | `0` (`0.00%` — all `needs_review`/`failed` per `v2.0.0`) |
| Total chunks / calls / retries (reconciled) | `114 / 114 / 41` | `185 / 185 / 48` (`0` failed after resume) |
| Actual total tokens (reconciled) | `1,088,531` | `1,450,549` |
| Tokens/contract (`median / p95 / max`) | `6,377 / 34,528 / 68,446` | `8,165 / 44,725 / 89,359` |
| Time/contract s (`median / p95 / max`) | `8.521 / 34.609 / 64.293` | `13.372 / 67.295 / 180.700` |

### Missed Targets
- **Core auto-accept error rate (`8.64%`, `19/220` scorable):** Higher than desirable for unsupervised auto-acceptance; `16` additional auto-accepted core values were unscorable due to blank `master_clauses.csv` cells.
- **Document completion (`98/102` `COMPLETED`):** `1` PDF missed by exact normalized-stem lookup (`HarpoonTherapeuticsInc`, trailing `_Option Agreement` suffix); `3` PDFs flagged `PARTIALLY_COMPLETED` because Tesseract OCR is not installed (`13` `ocr_unavailable` pages).
- **Per-field & micro regressions vs. baseline:** Lower on `all_15` micro presence F1 (`0.9129` vs `0.9149`), whole-doc 15/15 presence (`29/102` vs `33/102`), `cap_on_liability` (`0.7059` vs `0.7778`), `expiry_or_term` value F1 (`0.6809` vs `0.7050`), `non_compete` (`0.8261` vs `0.8780`), `audit_rights` (`0.8500` vs `0.8684`), `license_grant` (`0.8889` vs `0.9057`), and `insurance` (`0.8986` vs `0.9062`).
- **Highlightability & grounding tail:** `20/1,054` (`1.90%`) quotes could not be highlighted, `38/1,054` (`3.61%`) highlight partially only, and `29/1,054` (`2.75%`) quotes failed strict exact/normalized PDF grounding.
- **Token & latency overhead:** `+33.3%` total tokens and higher median/max latency than single-call baseline.

### Limitations
- **No OCR backend installed** — scanned/hybrid pages cannot be OCR'd and are flagged `ocr_unavailable` (`PARTIALLY_COMPLETED`), even when partial digital text exists.
- **High human review load under `v2.0.0`** — `1,257/1,515` (`82.97%`) fields remain `needs_review` (`+ 22 failed`) because `parties` and all `10` clauses always route to review.
- **Exact-stem PDF matching (`eval/split.py`)** — `resolve_contract_paths()` does not handle trailing suffixes such as `_Option Agreement` (`Harpoon`).
- **JSONL overwrite on resume** — resuming a `PARTIALLY_COMPLETED` doc replaces its earlier JSONL telemetry row (reconciled manually from logs in `final_test_report.md`).
- **Dataset & scope** — evaluated on CUAD English SEC filings (`n=102`); performance on handwritten, heavily scanned, non-English, or non-US agreements is unmeasured. Single-user local key mode only.
- **Free-tier API limits** — Gemini free tier (`500` RPD on `gemini-3.5-flash-lite`) required resuming across two quota windows and triggered `48` transient `503` retries.

---

## Project Structure

```text
├── app.py                   # Streamlit workbench UI
├── GOALS.md                 # Project goals, frozen versions, and Nine Guarantees
├── requirements.txt         # Pinned dependencies
├── .env.example             # Backend environment variable template
├── src/
│   ├── config.py            # Provider presets, version tags, guardrails
│   ├── fields.py            # 15 canonical contract fields registry
│   ├── models.py            # Pydantic schemas
│   ├── cache.py             # SQLite document/chunk cache
│   ├── review_store.py      # Isolated SQLite store for human review decisions
│   ├── ingestion/           # profiler.py, parser.py, normalizer.py, ocr.py, structure_detector.py
│   ├── llm/                 # client.py (Gemini & Groq adapters, retries, rate limits)
│   ├── pipeline/            # chunker.py, analysis.py, validator.py, comparison.py, entity_extractor.py
│   └── ui/                  # theme.py, components.py, pdf_viewer.py
├── eval/                    # split.py, baseline.py, runner.py, pdf_eval.py, scorer.py, rules & results/
└── tests/                   # unittest suite (test_pipeline.py, test_eval.py, test_phase3.py)
```

---

## Dataset Attribution

Evaluation uses the **Contract Understanding Atticus Dataset (CUAD v1)** by **The Atticus Project**, licensed under **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)**.

> Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021). *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review.* NeurIPS Datasets and Benchmarks.

The CUAD dataset (`data/`) and local caches (`.cache/`) are excluded from version control via `.gitignore`.
