# Final Held-Out Test Report (102 Official CUAD Test PDFs)

- **Commit:** `aacd60e44083f66ff964a5aaa34518c2e23402d0`
- **Timestamp (UTC):** `2026-12-30T10:03:13.896953+00:00`
- **Split:** `eval/splits.json` (`v2.0.0`) — **102** PDFs
- **Frozen versions:** `model=gemini-3.5-flash-lite`, `PROMPT=3.1.0`, `SCHEMA=3.1.0`, `PARSER=2.1.1`, `CHUNKER=2.1.0`, `MATCHING_RULES=1.2.0`, `AUTO_ACCEPT_RULES=2.0.0`
- **Grounded quote rate definition:** Primary = exact or whitespace-normalized match against the **PDF's extracted text**; Secondary = exact or whitespace-normalized match against canonical **`CUAD_v1.json` text**. **Fuzzy matches do not count.**

## 1. Side-by-Side Summary

| Metric | Baseline (parsed PDF text) | Production Pipeline (PDF) |
|---|---:|---:|
| Docs attempted / scored | 102 / 101 | 102 / 101 |
| Status counts | `{'COMPLETED': 101, 'FAILED': 1}` | `{'COMPLETED': 98, 'FAILED': 1, 'PARTIALLY_COMPLETED': 3}` |
| Macro Presence F1 (15) | 0.8726 | 0.8805 |
| Core-5 Presence F1 | 0.9495 | 0.9472 |
| Clause-10 Presence F1 | 0.8341 | 0.8471 |
| Micro Presence P / R / F1 | 0.9234 / 0.9066 / 0.9149 | 0.9014 / 0.9248 / 0.9129 |
| Mean Best-Span F1 (gold+) | 0.6193 | 0.6158 |
| Doc Hit Recall (exact / strict / partial) | 0.4981 / 0.6018 / 0.7263 | 0.5642 / 0.6368 / 0.7613 |
| **Primary Grounded Quote Rate (PDF, no fuzzy)** | **94.91%** (1007/1061) | **97.25%** (1025/1054) |
| Secondary Grounded Quote Rate (CUAD, no fuzzy) | 92.08% (977/1061) | 94.50% (996/1054) |
| Core Value Exact Accuracy (micro) | 0.6206 | 0.7561 |
| Core Value Mean F1 | 0.6912 | 0.8327 |
| Whole-Doc: all 4 single-value core exact (over 102 / scored) | 24/102 (23.53%) / 23.76% | 34/102 (33.33%) / 33.66% |
| Whole-Doc: all 15 presence exact (over 102 / scored) | 33/102 (32.35%) / 32.67% | 29/102 (28.43%) / 28.71% |
| Numeric/Date Conflicts Blocked | 97 | 99 |
| Total Pages / Extracted / Unread | — | 1638 / 1625 / 13 (101 found PDFs)* |
| Total Chunks / Succeeded / Failed (after resume) | 114 / — / — | 185 / 185 / 0 |
| Total LLM calls / retries | 114 / 41 | 185 / 48 (173 / 41 in latest JSONL)* |
| Actual tokens (in / out / total) | 1,028,491 / 60,040 / 1,088,531 | 1,450,549 total reconciled (1,139,402 / 206,288 / 1,345,690 in latest JSONL)* |
| Tokens/contract (median / p95 / max) | 6,377 / 34,528 / 68,446 | 8,165 / 44,725 / 89,359 |
| Time/contract s (median / p95 / max) | 8.521 / 34.609 / 64.293 | 13.372 / 67.295 / 180.700 |
| Largest-token contract | `GOOSEHEADINSURANCE,INC_04_02_2018-EX-10.6-Franchise Agreement` | `GOOSEHEADINSURANCE,INC_04_02_2018-EX-10.6-Franchise Agreement` |
| Slowest contract | `Monsanto Company - SECOND A_R EXCLUSIVE AGENCY AND MARKETING AGREEMENT ` | `GOOSEHEADINSURANCE,INC_04_02_2018-EX-10.6-Franchise Agreement` |

*\*Audit notes on reconciled execution totals:*
- **Pages (`1625/1638`):** Verified across all 101 found PDFs in `pipeline_cache.sqlite3` (`4` blank pages counted as extracted; `13` unread pages all `extraction_method="ocr_unavailable"` with Tesseract not installed: `Monsanto` p.`74` [`49` chars], `PRIMEENERGY` pp.`1–4` [`86–2,415` chars], `WESTERN COPPER` pp.`1–8` [`606–3,062` chars]). `Harpoon` was never loaded (`0/0`), so it is excluded from the page sum.
- **Calls vs. chunks (`173` latest JSONL vs. `185` chunks):** All **`185` chunks** were executed once and persisted as `185` rows in `pipeline_cache.sqlite3`. The latest JSONL row showed `173` calls and `1,345,690` tokens because resume passes overwrote `persisted[title]` for 4 docs: `GOOSEHEADINSURANCE` (`3` pass-1 calls / `24,827` tokens / `74.2s` overwritten by `7` pass-2 calls / `64,532` tokens / `106.5s`), `Monsanto` (`7` pass-2 calls / `70,340` tokens / `78.3s` overwritten by pass-3 cache hit `0`/`0`), `PRIMEENERGY` (`1` pass-2 call / `3,718` tokens / `5.0s` overwritten by pass-3 cache hit `0`/`0`), and `WESTERN COPPER` (`1` pass-2 call / `5,974` tokens / `8.3s` overwritten by pass-3 cache hit `0`/`0`). Reconciled sum: `173 + 3 + 7 + 1 + 1 = 185` calls; `1,345,690 + 104,859 = 1,450,549` tokens; `14` (pass 1) + `34` (pass 2) + `0` (pass 3) = **`48` retries** (input/output split unavailable for the `104,859` tokens recovered from stdout logs).

## 2. Core Field Value Precision, Recall & Counts (`MATCHING_RULES.md` v1.2.0)

| Field | System | TP | FP | FN | TN | gold+ | pred+ | P | R | F1 | Exact Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `parties` | Baseline | 32 | 69 | 65 | 0 | 97 | 101 | 0.3168 | 0.3299 | 0.3232 | 0.3299 |
| `parties` | Pipeline | 51 | 50 | 46 | 0 | 97 | 101 | 0.5050 | 0.5258 | 0.5152 | 0.5258 |
| `agreement_date` | Baseline | 63 | 18 | 17 | 12 | 80 | 81 | 0.7778 | 0.7875 | 0.7826 | 0.7875 |
| `agreement_date` | Pipeline | 66 | 13 | 14 | 14 | 80 | 79 | 0.8354 | 0.8250 | 0.8302 | 0.8250 |
| `effective_date` | Baseline | 42 | 23 | 15 | 31 | 57 | 65 | 0.6462 | 0.7368 | 0.6885 | 0.7368 |
| `effective_date` | Pipeline | 45 | 25 | 12 | 27 | 57 | 70 | 0.6429 | 0.7895 | 0.7087 | 0.7895 |
| `expiry_or_term` | Baseline | 49 | 31 | 10 | 21 | 59 | 80 | 0.6125 | 0.8305 | 0.7050 | 0.8305 |
| `expiry_or_term` | Pipeline | 48 | 34 | 11 | 19 | 59 | 82 | 0.5854 | 0.8136 | 0.6809 | 0.8136 |
| `governing_law` | Baseline | 43 | 38 | 33 | 20 | 76 | 81 | 0.5309 | 0.5658 | 0.5478 | 0.5658 |
| `governing_law` | Pipeline | 69 | 13 | 7 | 19 | 76 | 82 | 0.8415 | 0.9079 | 0.8734 | 0.9079 |
| `MICRO_CORE_DOC` | Baseline | 229 | 179 | 140 | — | 369 | 408 | 0.5613 | 0.6206 | 0.5894 | 0.6206 |
| `MICRO_CORE_DOC` | Pipeline | 279 | 135 | 90 | — | 369 | 414 | 0.6739 | 0.7561 | 0.7126 | 0.7561 |

- **`parties` entity-level:** Baseline `TP=146 FP=150 FN=129 P=0.4932 R=0.5309 F1=0.5114` | Pipeline `TP=211 FP=63 FN=64 P=0.7701 R=0.7673 F1=0.7687`.

## 3. Pipeline PDF Highlights & Review Gate (`AUTO_ACCEPT_RULES.md` v2.0.0)

- **Highlight split (`n=1054`):** `full_quote` = 996 (94.50%), `partial_quote` = 38 (3.61%), `none` = 20 (1.90%), combined = 98.10%.
- **Validator page accuracy:** 1006/1006 (100.00%), mismatches = 0.

| Group | Total | Auto-Accepted (Share) | Scorable | Correct | Errors | Unscorable | Error Rate | Needs Review | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `core` | 505 | 236 (46.73%) | 220 | 201 | 19 | 16 | 8.64% | 268 | 1 |
| `clause` | 1010 | 0 (0.00%) | 0 | 0 | 0 | 0 | N/A | 989 | 21 |
| `all_15` | 1515 | 236 (15.58%) | 220 | 201 | 19 | 16 | 8.64% | 1257 | 22 |

**`16` unscorable auto-accepted core values:** All `16` have `reason="no_gold_answer"` (blank cell in `master_clauses.csv`): **`6` `expiry_or_term`**, **`5` `agreement_date`**, **`3` `effective_date`**, **`2` `governing_law`**. Of those `16`, **`10`** have a gold span in `CUAD_v1.json` (unpopulated CSV answer) and **`6`** have neither a CSV answer nor a gold span.

## 4. Pipeline Incomplete / Failed Documents

- **`FAILED`** `HarpoonTherapeuticsInc_20200312_10-K_EX-10.18_12051356_EX-10.18_Development Agreement` — logged as `"PDF file not found on disk."` (`pages=0/0`). **Actual cause:** the PDF **exists on disk** at `data/CUAD_v1/full_contract_pdf/Part_I/Development/HarpoonTherapeuticsInc_20200312_10-K_EX-10.18_12051356_EX-10.18_Development Agreement_Option Agreement.pdf`; `eval/split.py:52-59` (`resolve_contract_paths()`) uses exact normalized-stem matching and does not match the trailing `_Option Agreement` suffix. (Unlike `eval/runner.py:104`, which has a prefix fallback in `load_core_answers()`.)
- **`PARTIALLY_COMPLETED`** `Monsanto Company - SECOND A_R EXCLUSIVE AGENCY AND MARKETING AGREEMENT ` — pages=87/88 unread=[74] chunks=7/7 reason=None
- **`PARTIALLY_COMPLETED`** `PRIMEENERGYRESOURCESCORP_04_02_2007-EX-10.28-COMPLETION AND LIQUIDITY MAINTENANCE AGREEMENT` — pages=0/4 unread=[1, 2, 3, 4] chunks=1/1 reason=None
- **`PARTIALLY_COMPLETED`** `WESTERN COPPER - NON-COMPETITION AGREEMENT` — pages=0/8 unread=[1, 2, 3, 4, 5, 6, 7, 8] chunks=1/1 reason=None

## 5. Slices by Contract Length (Pipeline)

| Bucket | Docs (OK) | Low Support | Macro F1 | Core F1 | Clause F1 | Micro F1 | Core Val Exact | PDF Grounded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `<20K` | 39 (38) | no | 0.8242 | 0.9445 | 0.7641 | 0.9015 | 0.7619 | 96.95% |
| `20K-60K` | 37 (37) | no | 0.8799 | 0.956 | 0.8418 | 0.916 | 0.7677 | 97.54% |
| `>60K` | 26 (26) | no | 0.8986 | 0.9349 | 0.8805 | 0.9181 | 0.7273 | 97.20% |

## 6. Slices by Contract Type (Pipeline)

| Type | Docs (OK) | Low Support | Macro F1 | Core F1 | Clause F1 | Micro F1 | Core Val Exact | PDF Grounded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Collaboration` | 9 (8) | no | 0.8821 | 0.9714 | 0.8375 | 0.9379 | 0.7812 | 97.89% |
| `License` | 6 (6) | no | 0.9283 | 0.9318 | 0.9265 | 0.9346 | 0.8421 | 98.53% |
| `Other` | 37 (37) | no | 0.8904 | 0.9428 | 0.8643 | 0.911 | 0.7479 | 97.17% |
| `Outsourcing` | 8 (8) | no | 0.7659 | 0.9511 | 0.6733 | 0.8909 | 0.8387 | 91.89% |
| `Reseller` | 25 (25) | no | 0.8557 | 0.9536 | 0.8067 | 0.9099 | 0.7732 | 96.72% |
| `Service` | 9 (9) | no | 0.8272 | 0.9303 | 0.7757 | 0.9139 | 0.641 | 100.00% |
| `Supply` | 8 (8) | no | 0.8302 | 0.9333 | 0.7786 | 0.9028 | 0.7188 | 98.94% |

## 7. Per-Field Results (Pipeline vs Baseline)

| Field | Sys | P | R | F1 | Best-Span F1 | PDF Grounded | CUAD Grounded |
|---|---|---:|---:|---:|---:|---:|---:|
| `parties` | Base | 1.0 | 1.0 | 1.0 | 0.4631 | 96.56% (281/291) | 96.22% (280/291) |
| `parties` | Pipe | 1.0 | 1.0 | 1.0 | 0.3668 | 98.90% (270/273) | 98.53% (269/273) |
| `agreement_date` | Base | 0.9753 | 0.8587 | 0.9133 | 0.7496 | 100.00% (85/85) | 91.76% (78/85) |
| `agreement_date` | Pipe | 0.9747 | 0.837 | 0.9006 | 0.2772 | 97.47% (77/79) | 89.87% (71/79) |
| `effective_date` | Base | 0.9385 | 0.8841 | 0.9104 | 0.5866 | 97.06% (66/68) | 94.12% (64/68) |
| `effective_date` | Pipe | 0.8857 | 0.8986 | 0.8921 | 0.4112 | 97.30% (72/74) | 95.95% (71/74) |
| `expiry_or_term` | Base | 0.9125 | 0.9481 | 0.9299 | 0.6374 | 91.86% (79/86) | 91.86% (79/86) |
| `expiry_or_term` | Pipe | 0.9146 | 0.974 | 0.9434 | 0.9293 | 97.80% (89/91) | 100.00% (91/91) |
| `governing_law` | Base | 1.0 | 0.9878 | 0.9939 | 0.6011 | 98.85% (86/87) | 98.85% (86/87) |
| `governing_law` | Pipe | 1.0 | 1.0 | 1.0 | 0.9722 | 98.89% (89/90) | 98.89% (89/90) |
| `termination_for_convenience` | Base | 0.8065 | 0.8929 | 0.8475 | 0.7997 | 94.29% (33/35) | 91.43% (32/35) |
| `termination_for_convenience` | Pipe | 0.7714 | 0.9643 | 0.8571 | 0.8429 | 100.00% (35/35) | 91.43% (32/35) |
| `cap_on_liability` | Base | 0.9655 | 0.6512 | 0.7778 | 0.4228 | 97.50% (39/40) | 95.00% (38/40) |
| `cap_on_liability` | Pipe | 0.96 | 0.5581 | 0.7059 | 0.3345 | 92.86% (26/28) | 89.29% (25/28) |
| `uncapped_liability` | Base | 0.5833 | 0.5833 | 0.5833 | 0.4144 | 100.00% (12/12) | 91.67% (11/12) |
| `uncapped_liability` | Pipe | 0.75 | 0.75 | 0.75 | 0.6805 | 100.00% (12/12) | 91.67% (11/12) |
| `anti_assignment` | Base | 0.9726 | 1.0 | 0.9861 | 0.7922 | 95.12% (78/82) | 92.68% (76/82) |
| `anti_assignment` | Pipe | 0.9589 | 0.9859 | 0.9722 | 0.7927 | 97.59% (81/83) | 95.18% (79/83) |
| `exclusivity` | Base | 0.8125 | 0.8125 | 0.8125 | 0.5677 | 86.67% (39/45) | 91.11% (41/45) |
| `exclusivity` | Pipe | 0.8158 | 0.9688 | 0.8857 | 0.6743 | 96.08% (49/51) | 90.20% (46/51) |
| `non_compete` | Base | 0.9474 | 0.8182 | 0.878 | 0.5136 | 92.86% (26/28) | 78.57% (22/28) |
| `non_compete` | Pipe | 0.7917 | 0.8636 | 0.8261 | 0.6148 | 93.75% (30/32) | 81.25% (26/32) |
| `change_of_control` | Base | 0.7917 | 0.76 | 0.7755 | 0.5285 | 84.62% (22/26) | 88.46% (23/26) |
| `change_of_control` | Pipe | 0.7667 | 0.92 | 0.8364 | 0.6658 | 88.89% (32/36) | 88.89% (32/36) |
| `audit_rights` | Base | 0.8462 | 0.8919 | 0.8684 | 0.6195 | 95.45% (42/44) | 90.91% (40/44) |
| `audit_rights` | Pipe | 0.7907 | 0.9189 | 0.85 | 0.6369 | 96.08% (49/51) | 92.16% (47/51) |
| `license_grant` | Base | 0.8421 | 0.9796 | 0.9057 | 0.7587 | 86.96% (80/92) | 76.09% (70/92) |
| `license_grant` | Pipe | 0.8136 | 0.9796 | 0.8889 | 0.7147 | 95.89% (70/73) | 87.67% (64/73) |
| `insurance` | Base | 0.8788 | 0.9355 | 0.9062 | 0.5922 | 97.50% (39/40) | 92.50% (37/40) |
| `insurance` | Pipe | 0.8158 | 1.0 | 0.8986 | 0.6394 | 95.65% (44/46) | 93.48% (43/46) |

## 8. Target Verdicts

*(Note: No fixed numeric accuracy thresholds were pre-committed in `MATCHING_RULES.md` or `AUTO_ACCEPT_RULES.md`; verdicts below judge each stated operational guarantee and pipeline-vs-baseline expectation objectively.)*

| Target / Expectation | Observed Result | Verdict |
|---|---|---|
| Zero transient chunk failures after resume | `185 / 185` chunks succeeded (`0` failed after 1 resume pass) | **PASS** |
| Daily-limit stop & resumable cache | Stopped cleanly at `#29` (`429 RESOURCE_EXHAUSTED`), resumed with zero duplicate calls | **PASS** |
| Exact validator page attribution (`sp.page`) | `1,006 / 1,006` (`100.00%`, `0` mismatches) | **PASS** |
| Zero API keys or `.env` files in repo/history | `0` working-tree hits, `0` git-history hits, `.env` / `data/` / `.cache/` gitignored | **PASS** |
| Beat baseline on Macro Presence F1 (15) | `0.8805` vs. `0.8726` (`+0.0079`) | **PASS** |
| Beat baseline on Core Value Exact Acc (micro) | `0.7561` vs. `0.6206` (`+0.1355`; `parties` entity F1 `0.7687` vs. `0.5114`) | **PASS** |
| Beat baseline on Primary PDF Grounding (no fuzzy) | `97.25%` (`1,025/1,054`) vs. `94.91%` (`1,007/1,061`) | **PASS** |
| Beat baseline on whole-doc 4-core exact | `34/102` (`33.33%`) vs. `24/102` (`23.53%`) | **PASS** |
| Beat baseline on `all_15` micro presence F1 & whole-doc 15/15 presence | `0.9129` vs. `0.9149` (`-0.0020`); `29/102` vs. `33/102` | **MISSED** |
| Low error rate on auto-accepted core fields | `19 / 220` errors (**`8.64%`** error rate at `46.73%` share; `16` unscorable) | **MISSED (needs review/tightening)** |
| Auto-accept coverage on clause fields | `0 / 1,010` (`0.00%` — routed to review by policy `v2.0.0`, leaving `82.97%` manual review load overall) | **POLICY-CONSTRAINED** |
| 100% document completion across 102 test PDFs | `98 COMPLETED`, `3 PARTIALLY_COMPLETED` (OCR unavailable), `1 FAILED` (`Harpoon` suffix mismatch) | **MISSED** |
| 100% PDF highlightability | `996` full (`94.50%`), `38` partial (`3.61%`), `20` none (`1.90%`) — `98.10%` combined | **PARTIAL** |
| Lower/comparable cost & latency vs. baseline | `+33.3%` tokens (`1,450,549` vs. `1,088,531`); median `13.37s` vs. `8.52s`, max `180.70s` vs. `64.29s` | **MISSED (trade-off for chunking + structured output)** |
| Per-field wins vs. baseline | Behind on `cap_on_liability` (`0.7059` vs. `0.7778`), `expiry_or_term` value F1 (`0.6809` vs. `0.7050`), `non_compete` (`0.8261` vs. `0.8780`), `audit_rights` (`0.8500` vs. `0.8684`), `license_grant` (`0.8889` vs. `0.9057`), `insurance` (`0.8986` vs. `0.9062`) | **MIXED / MISSED ON 6 FIELDS** |

## 9. Limitations

1. **No OCR backend installed:** Tesseract/tessdata is unavailable in this environment, so `13` pages across `3` contracts (`Monsanto` p.`74`, `PRIMEENERGY` pp.`1–4`, `WESTERN COPPER` pp.`1–8`) were marked `ocr_unavailable` and forced `PARTIALLY_COMPLETED` even when digital text existed on `PRIMEENERGY` and `WESTERN COPPER`.
2. **Exact-stem PDF resolver bug (`eval/split.py`):** `HarpoonTherapeuticsInc` exists on disk with trailing `_Option Agreement` suffix and was wrongly logged as missing (`FAILED`), reducing scored docs from `102` to `101`.
3. **Resume overwrites per-contract telemetry in JSONL:** Re-running a `PARTIALLY_COMPLETED` or interrupted contract replaces its previous JSONL line, dropping prior-pass `calls_made`, `retries_used`, and `actual_total_tokens` from the latest row (`173` vs. `185` calls; reconciled manually from stdout logs above).
4. **Core auto-accept error rate (`8.64%`) and missing CSV gold (`16` unscorable):** Current single-value core auto-accept rules still let `19/220` errors through; additionally, `16` auto-accepted values had blank `master_clauses.csv` cells (`10` had spans in `CUAD_v1.json`).
5. **High human review load under `v2.0.0`:** Because `parties` and all `10` clause fields always require review, `1,257 / 1,515` (`82.97%`) fields remain `needs_review` (`+ 22 failed`).
6. **Whole-document exact accuracy & non-verbatim quotes:** Only `34/102` (`33.33%`) contracts are exact on all 4 single-value core fields simultaneously; `29/1,054` (`2.75%`) quotes failed strict exact/normalized PDF grounding, and `20/1,054` (`1.90%`) could not be highlighted.
7. **Free-tier quota & transient `503` instability:** Gemini free tier (`500` RPD on `gemini-3.5-flash-lite`) required splitting the 102-PDF run across two quota windows and triggered `48` transient `503` retries.
8. **Single-user local key scope & dataset domain:** Backend `.env` keys satisfy key isolation only for local single-user use (multi-user hosting requires per-user keys). Results reflect CUAD US public-company SEC filings in English only (`test` split `n=102`) and do not establish performance on scanned, handwritten, or non-English agreements.
9. **Compact-quote vs. verbose-gold span F1:** `parties` (`0.3668`), `agreement_date` (`0.2772`), and `effective_date` (`0.4112`) show lower Best-Span F1 despite higher value accuracy because the pipeline extracts compact values while CUAD gold spans include surrounding boilerplate.
