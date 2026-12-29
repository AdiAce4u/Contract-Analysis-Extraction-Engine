# Pipeline Evaluation — gemini / gemini-3.5-flash-lite (train, n=20)

- **Scored docs:** 20 / 20 (errors: 0)
- **Macro Presence F1 (all 15):** 0.7474
- **Core-5 Presence F1:** 0.9472
- **Clause-10 Presence F1:** 0.6475
- **Micro Presence P / R / F1:** 0.8827 / 0.8412 / 0.8614
- **Mean Best-Span F1 (gold+):** 0.5116
- **Doc Hit Recall (exact / strict / partial):** 0.3353 / 0.4059 / 0.6412
- **Grounded Quote Rate:** 0.9401 (157/167)
- **Core Value Scoring (master_clauses.csv):** exact=0.6875 | mean_F1=0.7483 (support=80)
- **Numeric/Date Conflicts Blocked:** 18

| Field | Group | Pos | Pred+ | P | R | F1 | Span F1 | Exact | Strict | Partial | Grounded | ValExact | ValF1 | Conflicts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parties | core | 20 | 19 | 1.00 | 0.95 | 0.97 | 0.10 | 0.00 | 0.00 | 0.00 | 1.00 | 0.50 | 0.66 | 0 |
| agreement_date | core | 19 | 17 | 0.94 | 0.84 | 0.89 | 0.40 | 0.00 | 0.11 | 0.79 | 1.00 | 0.83 | 0.83 | 1 |
| effective_date | core | 17 | 16 | 1.00 | 0.94 | 0.97 | 0.45 | 0.24 | 0.24 | 0.76 | 1.00 | 0.93 | 0.93 | 6 |
| expiry_or_term | core | 15 | 15 | 0.93 | 0.93 | 0.93 | 0.79 | 0.60 | 0.67 | 0.73 | 0.93 | 0.20 | 0.20 | 3 |
| governing_law | core | 17 | 16 | 1.00 | 0.94 | 0.97 | 0.91 | 0.88 | 0.88 | 0.88 | 0.94 | 0.82 | 0.92 | 0 |
| termination_for_convenience | clause | 10 | 9 | 1.00 | 0.90 | 0.95 | 0.62 | 0.20 | 0.40 | 0.80 | 0.89 | - | - | 0 |
| cap_on_liability | clause | 12 | 7 | 0.86 | 0.50 | 0.63 | 0.26 | 0.25 | 0.25 | 0.50 | 0.86 | - | - | 0 |
| uncapped_liability | clause | 4 | 3 | 0.33 | 0.25 | 0.29 | 0.14 | 0.25 | 0.25 | 0.25 | 1.00 | - | - | 0 |
| anti_assignment | clause | 16 | 17 | 0.88 | 0.94 | 0.91 | 0.70 | 0.62 | 0.75 | 0.81 | 1.00 | - | - | 1 |
| exclusivity | clause | 6 | 8 | 0.25 | 0.33 | 0.29 | 0.22 | 0.00 | 0.17 | 0.33 | 0.89 | - | - | 0 |
| non_compete | clause | 1 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | - | 0 |
| change_of_control | clause | 3 | 4 | 0.75 | 1.00 | 0.86 | 0.74 | 1.00 | 1.00 | 1.00 | 1.00 | - | - | 1 |
| audit_rights | clause | 10 | 9 | 0.78 | 0.70 | 0.74 | 0.42 | 0.40 | 0.50 | 0.60 | 0.90 | - | - | 0 |
| license_grant | clause | 12 | 13 | 0.85 | 0.92 | 0.88 | 0.73 | 0.33 | 0.50 | 0.75 | 0.79 | - | - | 5 |
| insurance | clause | 8 | 9 | 0.89 | 1.00 | 0.94 | 0.62 | 0.25 | 0.38 | 0.88 | 0.89 | - | - | 1 |
