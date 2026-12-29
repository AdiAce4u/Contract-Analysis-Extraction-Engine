# PDF Evaluation — gemini / gemini-3.5-flash-lite (train, n=20)

- **Scored docs:** 20 / 20 (errors: 0)
- **Macro Presence F1 (all 15):** 0.8213
- **Core-5 Presence F1:** 0.9713
- **Clause-10 Presence F1:** 0.7462
- **Micro Presence P / R / F1:** 0.9181 / 0.9235 / 0.9208
- **Mean Best-Span F1 (gold+):** 0.6044
- **Doc Hit Recall (exact / strict / partial):** 0.5235 / 0.6000 / 0.7824
- **Grounded Quote Rate:** 0.9315 (204/219)
- **Core Value Scoring (master_clauses.csv):** exact=0.8 | mean_F1=0.8751 (support=80)
- **Numeric/Date Conflicts Blocked:** 19

| Field | Group | Pos | Pred+ | P | R | F1 | Span F1 | Exact | Strict | Partial | Grounded | ValExact | ValF1 | Conflicts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parties | core | 20 | 20 | 1.00 | 1.00 | 1.00 | 0.28 | 0.25 | 0.25 | 0.50 | 0.96 | 0.60 | 0.82 | 0 |
| agreement_date | core | 19 | 17 | 0.94 | 0.84 | 0.89 | 0.33 | 0.05 | 0.11 | 0.68 | 0.94 | 0.83 | 0.83 | 3 |
| effective_date | core | 17 | 17 | 1.00 | 1.00 | 1.00 | 0.45 | 0.35 | 0.35 | 0.88 | 1.00 | 0.87 | 0.87 | 6 |
| expiry_or_term | core | 15 | 16 | 0.94 | 1.00 | 0.97 | 0.93 | 0.87 | 0.93 | 0.93 | 0.94 | 0.90 | 0.90 | 3 |
| governing_law | core | 17 | 17 | 1.00 | 1.00 | 1.00 | 0.99 | 0.94 | 0.94 | 0.94 | 1.00 | 0.88 | 0.98 | 0 |
| termination_for_convenience | clause | 10 | 11 | 0.91 | 1.00 | 0.95 | 0.75 | 0.70 | 0.70 | 0.80 | 0.91 | - | - | 0 |
| cap_on_liability | clause | 12 | 8 | 1.00 | 0.67 | 0.80 | 0.30 | 0.33 | 0.50 | 0.50 | 0.75 | - | - | 0 |
| uncapped_liability | clause | 4 | 4 | 0.50 | 0.50 | 0.50 | 0.25 | 0.25 | 0.25 | 0.25 | 1.00 | - | - | 1 |
| anti_assignment | clause | 16 | 17 | 0.94 | 1.00 | 0.97 | 0.83 | 0.81 | 1.00 | 1.00 | 0.89 | - | - | 0 |
| exclusivity | clause | 6 | 8 | 0.50 | 0.67 | 0.57 | 0.56 | 0.33 | 0.50 | 0.50 | 0.90 | - | - | 0 |
| non_compete | clause | 1 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | - | 0 |
| change_of_control | clause | 3 | 4 | 0.75 | 1.00 | 0.86 | 0.74 | 0.67 | 1.00 | 1.00 | 1.00 | - | - | 1 |
| audit_rights | clause | 10 | 9 | 1.00 | 0.90 | 0.95 | 0.66 | 0.90 | 0.90 | 0.90 | 1.00 | - | - | 0 |
| license_grant | clause | 12 | 14 | 0.86 | 1.00 | 0.92 | 0.82 | 0.50 | 0.75 | 0.92 | 0.75 | - | - | 4 |
| insurance | clause | 8 | 9 | 0.89 | 1.00 | 0.94 | 0.64 | 0.50 | 0.62 | 1.00 | 0.90 | - | - | 1 |
