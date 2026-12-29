# Pipeline Evaluation — gemini / gemini-3.5-flash-lite (train, n=20)

- **Scored docs:** 20 / 20 (errors: 0)
- **Macro Presence F1 (all 15):** 0.8313
- **Core-5 Presence F1:** 0.9703
- **Clause-10 Presence F1:** 0.7618
- **Micro Presence P / R / F1:** 0.9133 / 0.9294 / 0.9213
- **Mean Best-Span F1 (gold+):** 0.6114
- **Doc Hit Recall (exact / strict / partial):** 0.5529 / 0.6176 / 0.7882
- **Grounded Quote Rate:** 0.9775 (261/267)
- **Core Value Scoring (master_clauses.csv):** exact=0.7875 | mean_F1=0.8913 (support=80)
- **Numeric/Date Conflicts Blocked:** 29

| Field | Group | Pos | Pred+ | P | R | F1 | Span F1 | Exact | Strict | Partial | Grounded | ValExact | ValF1 | Conflicts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parties | core | 20 | 20 | 1.00 | 1.00 | 1.00 | 0.41 | 0.55 | 0.60 | 0.65 | 0.98 | 0.50 | 0.83 | 0 |
| agreement_date | core | 19 | 16 | 1.00 | 0.84 | 0.91 | 0.23 | 0.00 | 0.00 | 0.58 | 1.00 | 0.89 | 0.89 | 5 |
| effective_date | core | 17 | 16 | 1.00 | 0.94 | 0.97 | 0.37 | 0.24 | 0.24 | 0.65 | 1.00 | 0.93 | 0.93 | 8 |
| expiry_or_term | core | 15 | 16 | 0.94 | 1.00 | 0.97 | 0.93 | 0.93 | 0.93 | 0.93 | 1.00 | 0.80 | 0.80 | 4 |
| governing_law | core | 17 | 17 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.88 | 0.98 | 0 |
| termination_for_convenience | clause | 10 | 10 | 1.00 | 1.00 | 1.00 | 0.80 | 0.70 | 0.80 | 0.90 | 1.00 | - | - | 1 |
| cap_on_liability | clause | 12 | 9 | 1.00 | 0.75 | 0.86 | 0.41 | 0.33 | 0.50 | 0.58 | 0.80 | - | - | 1 |
| uncapped_liability | clause | 4 | 6 | 0.50 | 0.75 | 0.60 | 0.35 | 0.25 | 0.25 | 0.50 | 1.00 | - | - | 1 |
| anti_assignment | clause | 16 | 17 | 0.94 | 1.00 | 0.97 | 0.80 | 0.81 | 0.94 | 0.94 | 1.00 | - | - | 0 |
| exclusivity | clause | 6 | 9 | 0.44 | 0.67 | 0.53 | 0.48 | 0.17 | 0.33 | 0.50 | 1.00 | - | - | 1 |
| non_compete | clause | 1 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | - | - | 0 |
| change_of_control | clause | 3 | 4 | 0.75 | 1.00 | 0.86 | 0.74 | 1.00 | 1.00 | 1.00 | 1.00 | - | - | 1 |
| audit_rights | clause | 10 | 10 | 0.90 | 0.90 | 0.90 | 0.68 | 0.80 | 0.80 | 0.90 | 1.00 | - | - | 0 |
| license_grant | clause | 12 | 13 | 0.92 | 1.00 | 0.96 | 0.83 | 0.58 | 0.83 | 1.00 | 0.94 | - | - | 6 |
| insurance | clause | 8 | 9 | 0.89 | 1.00 | 0.94 | 0.63 | 0.50 | 0.62 | 1.00 | 0.90 | - | - | 1 |
