# Project Goals & Nine Guarantees

## Purpose

A local, single-user legal contract analysis workstation that extracts **15 canonical contract fields** (5 core fields + 10 high-value clauses, defined in `src/fields.py`) with **verbatim quote provenance**, **deterministic verification**, **human accept/correct review**, and **auditable coverage reporting** — prioritizing correctness and auditability over speed.

## Architecture & Frozen Versions

- **Single-pass 15-field pipeline (`src/pipeline/analysis.py`):** structure-aware, token-budgeted chunking (`12K` tokens / `36K` chars on Gemini; `3.5K` / `11K` on Groq), one `ChunkFieldExtraction` pass per chunk, deterministic Python merge (multi-span `parties` & clauses; conflict raised only on single-value fields), SQLite chunk cache, and deterministic validator/review gate.
- **No separate entity call, no LLM reduction pass, no unbudgeted broad-schema fast path.**
- **Separate review store (`src/review_store.py`):** human accept/correct decisions live in `.cache/review_decisions.sqlite3`, isolated from the LLM extraction cache (`.cache/pipeline_cache.sqlite3`).
- **Frozen versions:**
  - Prompt: `PROMPT_VERSION = "3.1.0"`
  - Schema: `SCHEMA_VERSION = "3.1.0"`
  - Parser: `PARSER_VERSION = "2.1.0"`
  - Chunker: `CHUNKER_VERSION = "2.1.0"`
  - Evaluation matching rules: `eval/MATCHING_RULES.md` `v1.2.0`
  - Auto-accept rules: `eval/AUTO_ACCEPT_RULES.md` `v2.0.0`

## Evaluation Splits (`eval/splits.json` v2.0.0)

- **`train` (332 contracts):** schema selection, error inspection, rule calibration, and pipeline development.
- **`val` (76 contracts):** generalization checks (no tuning on `val` errors).
- **`test` (102 contracts):** official `TheAtticusProject/cuad` `data.zip` `test.json` titles, strictly held out until the final evaluation plan is executed.

## Deployment & API Key Scope

This application is **single-user and intended for local use** with backend `.env` API keys (`GEMINI_API_KEY` / `GROQ_API_KEY`). One backend key serving a single local user satisfies the key-isolation guarantee **only in single-user local mode** (no key is shown in the UI, logged, exported, or cached). Hosting for multiple users requires per-user API keys.

## Nine Guarantees & Test Mapping

| # | Guarantee | Automated Test(s) (`tests/test_phase3.py`) |
| ---: | --- | --- |
| 1 | Verify every field quote in code, storing page, character offsets, and match method. | `test_exact_normalized_and_fuzzy_offsets` |
| 2 | Check that the quote supports the value (date, party name, jurisdiction, clause numbers). | `test_value_supported_and_derived_date_detection` |
| 3 | Auto-accept only when all checks pass (exact/whitespace-normalized quote, supported value, no conflict, full coverage, eligible single-value core field — `parties` and clauses always need review); `not_found` only when all pages and chunks succeeded, else `failed`. | `test_auto_accept_gate_and_confidence_bands`, `test_not_found_vs_failed_explicit` |
| 4 | Send derived/calculated dates and indirect date references to review. | `test_value_supported_and_derived_date_detection`, `test_auto_accept_gate_and_confidence_bands` |
| 5 | Set confidence band from deterministic checks, never from model-reported confidence. | `test_auto_accept_gate_and_confidence_bands` |
| 6 | Include model, prompt, schema, parser, and chunker versions in every result and export. | `test_versions_present_in_results_and_export_bundle` |
| 7 | Reject encrypted, corrupt, oversized (`>25 MB` / `>200` pages), and fully scanned PDFs with a readable reason; every document ends in a defined status (`COMPLETED`, `PARTIALLY_COMPLETED`, `FAILED`). | `test_pdf_guardrails_reject_oversized_corrupt_encrypted_and_toomanypages`, `test_fully_scanned_pdf_rejected_with_readable_reason`, `test_every_document_ends_in_defined_status_with_readable_reason` |
| 8 | Mark partly scanned PDFs `PARTIALLY_COMPLETED` and list unread pages. | `test_partly_scanned_pdf_marked_partial_with_unread_pages` |
| 9 | Record actual token usage from each response; on a daily-limit error, stop, save progress, and allow resume; never write API keys to logs, cache, or exports. | `test_actual_token_usage_and_daily_limit_classification`, `test_daily_limit_stops_saves_progress_and_allows_resume`, `test_no_api_key_in_logs_cache_or_exports` |
