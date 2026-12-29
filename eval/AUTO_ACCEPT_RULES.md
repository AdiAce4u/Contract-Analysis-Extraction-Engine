# Auto-Accept & Review Rules (Written Before Measuring)

**Version:** `2.0.0`
**Frozen Upstream:** Prompt `v3.1.0`, Schema `v3.0.0`, Matching Rules `v1.2.0` (unchanged)

## Changelog

- **v2.0.0 (2026-12-29):** Added policy rule #6: **`parties` and all 10 clause fields ALWAYS require human review** (`parties_always_review` / `clause_always_review`). Only the 4 single-value core fields (`agreement_date`, `effective_date`, `expiry_or_term`, `governing_law`) are eligible for `auto_accepted`. All scoring rules in `MATCHING_RULES.md` `v1.2.0` remain unchanged.
- **v1.0.0 (2026-12-29):** Initial auto-accept gate rules written before first measurement.

## 1. Auto-Accept Eligibility Gate

A single extracted field (`MergedFieldResult`) receives `review_status = "auto_accepted"` and `confidence_band = "high"` **if and only if ALL** of the following deterministic checks pass:

1. **Present (`status == "found"`):** `not_found`, `conflict`, and `failed` fields are **never** auto-accepted.
2. **Verbatim quote (`quote_match_method in {"exact", "normalized"}`):**
   - `"exact"`: exact contiguous substring match in extracted page/document text.
   - `"normalized"`: contiguous substring match after **whitespace/case-only** normalization.
   - `"fuzzy"` (including OCR-tolerant punctuation-stripped matches and `SequenceMatcher.ratio() >= 0.82`), `"missing_quote"`, and `"not_found"` are **always sent to review**.
3. **Value supported by quote (`value_supported is True`):**
   - **Dates (`agreement_date`, `effective_date`, `expiry_or_term`):**
     - If `value` contains a calendar date `(Y, M, D)`, that exact date must appear inside `quote`.
     - If `value` contains a calendar date that is NOT in `quote` and `quote` contains a relative term duration (e.g., `"6 months"`, `"2 years"`), flag **`is_derived_value = True`** (`derived_calculated_date`) and send to review.
     - If `value` states a relative duration, its primary `(number, unit)` must appear inside `quote`.
     - Otherwise at least 60% of significant normalized tokens in `value` must appear in `quote`.
   - **Parties (`parties`):** every individual party name in `value` (after stripping parenthetical aliases and punctuation) must appear in `quote`.
   - **Governing Law (`governing_law`):** every normalized jurisdiction token in `value` must appear in `quote`.
   - **Clause fields (10):** every numeric token in `value` (if any) must appear in `quote`, and at least 50% of significant normalized tokens in `value` must appear in `quote`.
4. **No conflict:** `status != "conflict"` (single-value fields with differing values across chunks are sent to review with `conflict_across_chunks`).
5. **Full coverage:** every document page was read (no `failed_pages`, no `ocr_unavailable_pages`) **and** every chunk succeeded (no `failed_chunks`).
6. **Eligible field policy (`v2.0.0`):** **`parties` and all 10 clause fields ALWAYS require review** (`parties_always_review` / `clause_always_review`). Only the 4 single-value core fields (`agreement_date`, `effective_date`, `expiry_or_term`, `governing_law`) are eligible for `auto_accepted`.

Model-reported confidence scores are **never** used to set `review_status` or `confidence_band`.

## 2. Confidence Bands

- **`high`**: `review_status == "auto_accepted"` (all 5 checks passed).
- **`medium`**: `review_status == "needs_review"` AND `status == "found"` with a verbatim or fuzzy (`>= 0.82`) quote needing human confirmation (e.g., `derived_calculated_date`, `value_not_supported_by_quote`, `fuzzy_quote_match`, or `incomplete_coverage`).
- **`low`**: `status in {"failed", "not_found", "conflict"}`, `missing_quote`, or `quote_not_found`.

## 3. Definition of a Correct Auto-Accepted Value

Reported separately for **Core (5)** and **Clause (10)** fields, using the frozen `MATCHING_RULES.md` `v1.2.0` scorer:

- **Core field auto-accept is `correct` iff:** `score_core_value(...)` returns `applicable == True` AND `exact == True` (doc-level exact match on dates/duration/`governing_law`, and exact normalized party-set match on `parties`). Any `applicable == False` (empty/unparseable gold CSV cell) auto-accept is reported separately as `unscorable` rather than silently counted as correct. *(For `parties`, individual entity-level precision is also noted for context.)*
- **Clause field auto-accept is `correct` iff:** `gold_present == True` AND `doc_partial_hit == True` (matching `MATCHING_RULES.md` `v1.2.0` including the numeric/date mismatch guard). False positives (`gold_present == False`) and wrong-clause / numeric-mismatch hits (`doc_partial_hit == False`) count as **`auto_accepted_error`**. *(Strict/exact hit rates among auto-accepted clauses are also reported alongside.)*

## 4. Reported Metrics

For **Core (5)** and **Clause (10)** separately, on `train` first (tuning threshold/support rules strictly on `train` if needed) and then on `val` once:
- `total_fields` (`n_docs * 5` / `n_docs * 10`)
- `auto_accepted_count` and `auto_accepted_share` (`auto_accepted / total_fields`)
- `auto_accepted_scorable`, `auto_accepted_correct`, `auto_accepted_errors`, `auto_accepted_unscorable`
- `auto_accept_error_rate` (`auto_accepted_errors / auto_accepted_scorable`)
- `needs_review_count`, `failed_count`
- `review_reasons` frequency breakdown
