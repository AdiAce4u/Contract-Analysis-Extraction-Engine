# Final Held-Out Test Plan (Written Before Running Test)

**Status:** Frozen plan — **not yet executed**.
**Split:** `eval/splits.json` (`v2.0.0`) — official `TheAtticusProject/cuad` `data.zip` `test.json` (**102 contracts**).
**Rule:** Zero inspection of test contracts, test labels, or test errors prior to execution. Do **not** tune prompts, rules, chunk sizes, or parser code after running test.

## 1. Contract IDs & Input Format

- **Contract IDs:** All **102** titles stored under `"test"` in `eval/splits.json` (`v2.0.0`).
  - *Do not alter or cherry-pick the list.*
- **Input format:** Actual **PDF files** from `data/CUAD_v1/full_contract_pdf/` (resolved via normalized stem matching in `eval/split.py`).
  - Any PDF missing on disk, exceeding the `25 MB` / `200 page` limit, encrypted, corrupt, or fully scanned without OCR is recorded explicitly in the denominator as `FAILED` / `error` with its exact readable reason — never silently dropped.
  - Partly scanned PDFs are recorded as `PARTIALLY_COMPLETED` with exact `unread_pages` listed; unfound fields on those documents remain `status="failed"`, never `"not_found"`.

## 2. Systems Compared (Same 102 PDFs, Same Model)

1. **Baseline (`eval/baseline.py`):**
   - Single structured call per contract (`BaselineFieldExtraction` list-of-strings schema), plain non-overlapping character splits only when exceeding the single-call budget (`101,531` chars on Gemini).
   - No verification, no overlap, no dedup, no value normalization, no review gate.
   - Input text extracted cleanly via `extract_pages()` + `normalize_document()` (same parser input as pipeline) so PDF parsing is held constant between baseline and pipeline.
2. **Production Pipeline (`src/pipeline/analysis.py`):**
   - Exact production `run_analysis_pipeline(pdf_bytes, ...)` with `enable_validation=True`, `max_concurrency=1`, persistent per-run SQLite chunk cache under `.cache/eval_<run_name>`.
   - Same single-pass 15-field `ChunkFieldExtraction` schema, `12K` token / `36K` char chunks on Gemini, deterministic merge (multi-span `parties` & clauses; conflict on single-value fields only), quote verification with page + char offsets, value support check, and `AUTO_ACCEPT_RULES.md` `v2.0.0` review gate.

## 3. Exact Frozen Versions

- **Provider / Model:** `gemini` / `gemini-3.5-flash-lite` (log reported `model_version` on every response)
- **`PROMPT_VERSION`:** `"3.1.0"`
- **`SCHEMA_VERSION`:** `"3.1.0"`
- **`PARSER_VERSION`:** `"2.1.1"` (updated after fixing page-number-only blank page handling in `normalizer.py`, `sp.page` propagation in `analysis.py`, and smart-quote fallback in `pdf_viewer.py`)
- **`CHUNKER_VERSION`:** `"2.1.0"`
- **`MATCHING_RULES.md`:** `"1.2.0"`
- **`AUTO_ACCEPT_RULES.md`:** `"2.0.0"`

*(Record the exact git commit hash and any version bump in the final test summary JSON.)*

## 4. Metrics Reported (No Tuning After Execution)

1. **Execution & Coverage:**
   - Total PDFs attempted (`102`), `COMPLETED`, `PARTIALLY_COMPLETED`, `FAILED`, missing/rejected PDFs with reasons.
   - Total pages, extracted pages, `unread_pages`, total chunks, successful chunks, failed chunks, total LLM calls, retries, discarded findings (`discarded_reasons`), conflict fields, failed fields.
   - **Actual token usage** (`actual_input_tokens`, `actual_output_tokens`, `actual_total_tokens`) and wall-clock time.
2. **Extraction Quality (all 15 fields, plus Core-5 & Clause-10):**
   - Macro Presence F1, Core-5 Presence F1, Clause-10 Presence F1, Micro Presence P / R / F1.
   - Mean Best-Span F1 (gold+), Doc Hit Recall (`exact` / `strict` / `partial`).
   - **Grounded Quote Rate:**
     - **Primary:** exact or whitespace-normalized match against the **PDF's own extracted text** (after `extract_pages()` + `normalize_document()`). **Fuzzy matches do not count.**
     - **Secondary:** exact or whitespace-normalized match against canonical **`CUAD_v1.json` text**. **Fuzzy matches do not count.**
     - Reported separately with `grounded / total_quotes` counts (never blending primary and secondary or counting fuzzy matches as grounded).
   - Numeric/Date Conflicts Blocked.
3. **Core Field Value Quality (`MATCHING_RULES.md` `v1.2.0`):**
   - Value-level Precision, Recall, F1, Exact Accuracy, and `TP / FP / FN / gold+ / pred+` counts for each of the 5 core fields + `MICRO_CORE_DOC` (+ entity-level P/R/TP/FP/FN for `parties`).
4. **Review Gate (`AUTO_ACCEPT_RULES.md` `v2.0.0`):**
   - Auto-accepted count & share, scorable, correct, errors, unscorable, **auto-accept error rate**, `needs_review`, `failed`, and full `review_reasons` breakdown for **Core (5)**, **Clause (10)**, and **All-15**.
5. **Whole-Document Accuracy:**
   - Share of contracts where **all 4 single-value core fields** (`agreement_date`, `effective_date`, `expiry_or_term`, `governing_law`) are exact (`all_4_core_exact_docs / total_docs`).
   - Share of contracts where **all 15 fields** match on presence (`all_15_presence_exact_docs / total_docs`).
6. **Per-Contract Cost & Latency:**
   - Actual tokens per contract: **typical** (median), **p95**, and **slowest / largest** (max).
   - Wall-clock seconds per contract: **typical** (median), **p95**, and **slowest** (max).
7. **Sliced Breakdowns:**
   - **By contract length:** short (`< 20,000` chars), medium (`20,000–60,000` chars), long (`> 60,000` chars).
   - **By contract type:** grouped from CUAD contract filename type (e.g., License, Supply, Service, Collaboration, Outsourcing, Reseller, Amendment, Other); buckets with `n < 5` explicitly flagged as low-support.
8. **PDF Highlightability:**
   - Split into **`full_quote`**, **`partial_quote`**, and **`none`**, plus exact page-accuracy check against validator `matched_page` using `src/ui/pdf_viewer.py` (`render_pdf_page_with_highlight_status`).

## 5. Daily-Limit, Failure & Resume Policy

- On `DailyLimitError`, stop immediately, preserve all cached chunks in `.cache/eval_<run_name>`, record `stopped_reason="daily_limit"`, and resume after quota resets — retrying **only** unfinished/failed chunks.
- On transient `503` / `429` errors, bounded retries run with exponential backoff. **Resume failed chunks until done:** rerun `pdf_eval.py` (with resume enabled) after any pass with `PARTIALLY_COMPLETED` contracts so **only** the failed chunks are retried, repeating up to 3 resume passes until `0` transient chunk failures remain (any contract still incomplete/rejected after resume passes stays explicitly in the denominator with its exact reason).
- Never silently omit failed/rejected contracts from the final denominator.
- Store **no API keys** in logs, JSONL, summary reports, or cache.
