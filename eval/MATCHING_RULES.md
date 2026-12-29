# Evaluation Matching Rules

**Version:** `1.2.0`
**Dataset:** `CUAD_v1` (510 contracts, frozen split in `eval/splits.json` `v2.0.0`, `seed=42`)
- **train:** 332 contracts (remaining 408 excluding val) — schema selection, baseline inspection, prompt/pipeline iteration
- **val:** 76 contracts (~15% of 510) — comparing candidate pipeline versions
- **test:** 102 contracts — locked to official `TheAtticusProject/cuad` `data.zip` `test.json` titles only (held out until final evaluation; `eval/runner.py` refuses `--split test` unless `--allow-test` is passed)

## Changelog

- **v1.2.0 (2026-12-29):**
  - Updated `expiry_or_term` value scoring: when the contract's labelled `CUAD_v1.json` term span states a relative duration rather than an explicit calendar date (e.g., `"six (6) months"`, `"five (5) years"`, `"first anniversary"`), score the extracted term against the **labelled term wording**, requiring matching **duration number AND unit** (`day`, `week`, `month`, `year`). Explicit calendar dates continue to score exact `(YYYY, MM, DD)` against `master_clauses.csv`.
  - Documented prompt `v3.1.0` verbatim-quote rules (no `"..."`, shortest complete sentence for long clauses, one span per party quoting just the name) and per-span `chunk_id` tracking.
- **v1.1.0 (2026-12-29):**
  - Switched `eval/splits.json` (`v2.0.0`) so `test` equals CUAD's official 102 `test.json` titles (`train=332`, `val=76`, `test=102`).
  - Distinguished field cardinality: `parties` and all 10 clause fields (`cardinality="multiple"`) hold multiple evidence spans without raising conflicts; `"conflict"` is raised **only** for the 4 single-value fields (`agreement_date`, `effective_date`, `expiry_or_term`, `governing_law`).
  - Added **Section 6: Core Field Value Scoring** using `master_clauses.csv` `*-Answer` columns (`parties`, `agreement_date`, `effective_date`, `expiry_or_term`, `governing_law`).
- **v1.0.0 (2026-12-29):** Initial frozen span-matching and presence-scoring rules before the first baseline run.

## 1. Tracked Fields

All 15 fields are defined in `src/fields.py` (5 core fields + 10 clause fields).
Prevalence counts were computed strictly on `train` (n=332). Every field clears the `>= 10%` threshold (lowest: `change_of_control`, 75/332 = 22.6%).

## 2. Text Normalization

Before comparing predicted spans against CUAD gold spans:
1. Apply Unicode `NFKC` normalization and lowercase.
2. Convert curly/typographic quotes (`“ ” ‘ ’`) and dashes (`– —`) to ASCII equivalents.
3. Collapse all whitespace (spaces, newlines, tabs) to a single space.
4. Strip leading/trailing punctuation and list markers (`.,;:()[]"'`).

Tokenization extracts alphanumeric word tokens (`[a-z0-9]+`, keeping digits intact).

## 3. Span Comparison Metrics

For every `(predicted_span, gold_span)` pair on a field:
- **Exact Match (`exact_match`):** `normalize_text(pred) == normalize_text(gold)`.
- **Token F1 (`token_f1`):** Standard SQuAD bag-of-tokens F1 between `tokenize(pred)` and `tokenize(gold)`.
- **Containment (`containment`):** `len(pred_tokens & gold_tokens) / max(1, len(gold_tokens))`.
- **Numeric / Date Guard (`numeric_conflict`):**
  - Extract numeric values (`\d+(?:[.,]\d+)*`) from normalized text (ignoring commas inside numbers like `1,000`).
  - For **`date` fields** (`agreement_date`, `effective_date`, `expiry_or_term`): if gold contains numbers (e.g., year/day), predicted must share the **exact same set of normalized numbers AND any month names present in gold**. Otherwise `numeric_conflict = True` and lenient match is **blocked**.
  - For **`clause_spans` fields**: if gold contains numbers (e.g., `30`, `60`, `1000000`, `12`) and predicted has high lexical overlap (`token_f1 >= 0.50`) yet misses any number from gold (`g_nums - p_nums`), set `numeric_conflict = True` and **block lenient match**.
- **Jurisdiction Guard (`governing_law`):**
  - Strip boilerplate legal words (`the`, `laws`, `law`, `of`, `state`, `commonwealth`, `republic`, etc.).
  - Require non-empty remaining jurisdiction tokens to match (`gold_jur_tokens <= pred_jur_tokens` AND no conflicting extra jurisdiction token unless exact match). `"State of Delaware"` vs `"State of New York"` never matches even with high boilerplate overlap.

## 4. Match Tiers

A `(pred, gold)` pair resolves to one tier:
1. **`exact`:** `normalize_text(pred) == normalize_text(gold)`.
2. **`strict`:** `token_f1 >= 0.80` and `not numeric_conflict` and jurisdiction guard passes (or exact jurisdiction tokens agree for `governing_law`).
3. **`partial` (lenient hit @ 0.5):** `token_f1 >= 0.50` OR (`containment >= 0.80` for `clause_spans` when `len(gold_tokens) >= 6` and `len(pred_tokens) <= 4 * len(gold_tokens)`), **provided** `not numeric_conflict` and jurisdiction guard passes.
4. **`no_match`:** Everything else (including any `numeric_conflict` or jurisdiction conflict).

Fuzzy/partial matches are always reported separately from `exact` and `strict` matches — never merged into exact-match counts.

## 5. Field-Level Presence & Span Scoring

For each `(document, field)`:
- **Presence / Absence (binary):** `TP`, `FP`, `FN`, `TN` -> `presence_precision`, `presence_recall`, `presence_f1`.
- **Best-gold span F1 & doc hit tier:** across all predicted spans (including multi-span `parties` and clause fields).
- **Quote Grounding:** fraction of predicted non-empty quotes appearing verbatim in source text after whitespace/case normalization (`grounded_quote_rate`).

## 6. Core Field Value Scoring (`master_clauses.csv`)

For the 5 core fields, evaluate extracted **values** (using `pred_values[field_id]` when provided by the pipeline, otherwise joining `predictions[field_id]` for quote-only baselines) against `master_clauses.csv` `*-Answer` columns:

- **`agreement_date`, `effective_date`** (`*-Answer` formatted e.g. `5/8/14`, `12/31/14`):
  - Parse both gold and predicted values to `(year, month, day)` supporting `M/D/YY`, `M/D/YYYY`, `YYYY-MM-DD`, `"Month D, YYYY"`, and `"Dth day of Month, YYYY"`. Two-digit year pivot: `00–35` -> `2000 + y`, `36–99` -> `1900 + y`.
  - Exact match iff `pred_date == gold_date`. Any differing year/month/day or unparseable prediction scores `0.0` (no partial credit).
- **`expiry_or_term`** (explicit calendar date OR stated relative term):
  - Check whether the labelled `CUAD_v1.json` `Expiration Date` span(s) contain an explicit calendar date.
  - **If explicit calendar date (or no duration phrase in gold span):** score exact `(year, month, day)` against `master_clauses.csv` `Expiration Date-Answer`, identical to the other date fields.
  - **If stated relative term (duration wording, no explicit calendar date in gold span):** extract normalized `(number, unit)` pairs (supporting digits, parenthetical repeats like `"two (2) year(s)"`, spelled-out numbers `one–thirty`, and ordinals like `"first anniversary"` -> `(1, "year")`) from both gold span wording and predicted value. Match **iff the primary `(number, unit)` agrees exactly** (both number AND unit must match; `"2 years"` never matches `"2 months"` or `"5 years"`).
- **`governing_law`** (`Governing Law-Answer`, e.g. `Delaware`, `Ontario, Canada`):
  - Extract jurisdiction tokens via `extract_jurisdiction_tokens()`.
  - Exact match iff `pred_jur_tokens == gold_jur_tokens` (and non-empty).
- **`parties`** (`Parties-Answer`, semicolon-separated entity names with optional parenthetical aliases like `("Company")`):
  - Split on `;` (and `" and "` only when a single unsplit string looks like a prose clause), strip parenthetical aliases `(...)`, normalize whitespace and corporate punctuation (`.` `,`).
  - Greedy 1-to-1 matching between predicted and gold party names where normalized exact match OR `token_f1 >= 0.80` counts as a hit.
  - Reports `value_f1` (party-set F1) and `value_exact` (all gold parties matched with zero unmatched extras).
- Empty / `"None"` / `"No"` / unparseable gold cells in `master_clauses.csv` are excluded from the value-scoring denominator and counted separately (`value_support`).

## 7. Aggregate Metrics

Reported in every run summary:
- `macro_presence_f1`, `core_presence_f1`, `clause_presence_f1`
- `micro_presence_precision`, `micro_presence_recall`, `micro_presence_f1`
- `mean_best_span_f1`, `doc_exact_recall`, `doc_strict_recall`, `doc_partial_recall`
- `core_value_exact_acc`, `core_value_mean_f1`, `core_value_support`
- `grounded_quote_rate`, `numeric_conflict_count`
- `error_docs` (failed contracts — always reported separately and never silently dropped)
