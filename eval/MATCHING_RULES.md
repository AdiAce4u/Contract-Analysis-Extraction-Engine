# Evaluation Matching Rules (Frozen Before Baseline Run)

**Version:** `1.0.0`
**Dataset:** `CUAD_v1` (510 contracts, frozen split in `eval/splits.json`, `seed=42`)
- **train:** 357 contracts (70%) — schema selection, baseline inspection, prompt/pipeline iteration
- **val:** 76 contracts (15%) — comparing candidate pipeline versions
- **test:** 77 contracts (15%) — held out until final evaluation only (`eval/runner.py` blocks `--split test` unless `--allow-test` is passed explicitly)

## 1. Tracked Fields

All 15 fields are defined in `src/fields.py` (5 core fields + 10 clause fields).
Prevalence counts were computed strictly on `train` (n=357). Every field clears the `>= 10%` threshold (lowest: `uncapped_liability`, 77/357 = 21.6%).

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
  - For **`clause_spans` fields**: if gold contains numbers (e.g., `30`, `60`, `1000000`, `12`) and predicted has high lexical overlap (`token_f1 >= 0.50`) yet introduces/drops/alters numbers relative to gold (`pred_nums != gold_nums`), check whether gold numbers are all present in pred. If any gold number is missing from pred (e.g., `"30 days"` vs `"60 days"`), set `numeric_conflict = True` and **block lenient match**.
- **Jurisdiction Guard (`governing_law`):**
  - Strip boilerplate legal words (`the`, `laws`, `law`, `of`, `state`, `commonwealth`, `republic`, `united`, `states`, `country`, `governed`, `by`, `construed`, `in`, `accordance`, `with`, `without`, `regard`, `to`, `its`, `conflict`, `conflicts`, `principles`, `internal`, `and`, `for`, `under`).
  - Require non-empty remaining jurisdiction tokens to match (`gold_jur_tokens <= pred_jur_tokens` AND no conflicting extra jurisdiction token unless exact match). `"State of Delaware"` vs `"State of New York"` never matches even with high boilerplate overlap.

## 4. Match Tiers

A `(pred, gold)` pair resolves to one tier:
1. **`exact`:** `normalize_text(pred) == normalize_text(gold)`.
2. **`strict`:** `token_f1 >= 0.80` and `not numeric_conflict` and jurisdiction guard passes.
3. **`partial` (lenient hit @ 0.5):** `token_f1 >= 0.50` OR (`containment >= 0.80` for `clause_spans` when `len(gold_tokens) >= 6` and `len(pred_tokens) <= 4 * len(gold_tokens)`), **provided** `not numeric_conflict` and jurisdiction guard passes.
4. **`no_match`:** Everything else (including any `numeric_conflict` or jurisdiction conflict).

Fuzzy/partial matches are always reported separately from `exact` and `strict` matches — never merged into exact-match counts.

## 5. Field-Level Scoring

For each `(document, field)`:
- **Presence / Absence (binary):**
  - `gold_present = len(gold_spans) > 0`
  - `pred_present = len(pred_spans) > 0`
  - Contributes to `TP`, `FP`, `FN`, `TN` -> `presence_precision`, `presence_recall`, `presence_f1`.
- **Span-level greedy matching (when both `gold_present` and `pred_present`):**
  - Compute pairwise `token_f1` matrix and assign highest-scoring pair greedily (1-to-1) for precision/recall reporting of individual spans.
  - Also record **best-gold span F1** (for each gold span, max `token_f1` against any predicted span) and **document field hit**:
    - `doc_exact_hit`: at least one gold span achieved `exact`.
    - `doc_strict_hit`: at least one gold span achieved `exact` or `strict`.
    - `doc_partial_hit`: at least one gold span achieved `exact`, `strict`, or `partial`.
- **Quote Grounding (diagnostic only; baseline does no verification):**
  - Normalize both the contract `source_text` and each predicted quote (collapse whitespace, lowercase, ASCII quotes/dashes).
  - Record whether each predicted quote appears verbatim as a substring in `source_text` (`grounded_quote_rate`).

## 6. Aggregate Metrics

Reported in every run summary:
- `macro_presence_f1` (all 15 fields)
- `core_presence_f1` (5 core fields)
- `clause_presence_f1` (10 clause fields)
- `micro_presence_precision`, `micro_presence_recall`, `micro_presence_f1`
- `mean_best_span_f1` (mean over all gold-positive `(doc, field)` instances; missing predictions score `0.0`)
- `doc_exact_recall` / `doc_strict_recall` / `doc_partial_recall` (fraction of gold-positive `(doc, field)` instances hitting that tier)
- `numeric_conflict_count` (predicted spans blocked due to changed numbers/dates)
- `grounded_quote_rate` (fraction of predicted quotes found verbatim in source text)
- `error_docs` (failed contracts — always reported separately and never silently dropped)

## 7. Baseline Rules

- Input text: `CUAD_v1.json` canonical `context` (isolates extraction quality from PDF/OCR parsing).
- Model: same configured provider/model ID as the main pipeline.
- Calls: single structured call per contract; no verification, no entity pass, no overlap, no reconciliation.
- Splitting: split using plain non-overlapping character chunks **only** when estimated tokens exceed the provider's single-call `max_input_tokens` budget (minus prompt/schema/safety margin), then concatenate predicted string lists per field.
