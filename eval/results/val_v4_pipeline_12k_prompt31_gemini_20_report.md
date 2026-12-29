# Pipeline Evaluation — gemini / gemini-3.5-flash-lite (val, n=20)

- **Scored docs:** 20 / 20 (errors: 0)
- **Macro Presence F1 (all 15):** 0.8652
- **Core-5 Presence F1:** 0.9272
- **Clause-10 Presence F1:** 0.8342
- **Micro Presence P / R / F1:** 0.8907 / 0.8859 / 0.8883
- **Mean Best-Span F1 (gold+):** 0.5830
- **Doc Hit Recall (exact / strict / partial):** 0.5652 / 0.5978 / 0.6848
- **Grounded Quote Rate:** 0.9619 (227/236)
- **Core Value Scoring (master_clauses.csv):** exact=0.6988 | mean_F1=0.7588 (support=83)
- **Numeric/Date Conflicts Blocked:** 36

| Field | Group | Pos | Pred+ | P | R | F1 | Span F1 | Exact | Strict | Partial | Grounded | ValExact | ValF1 | Conflicts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parties | core | 20 | 20 | 1.00 | 1.00 | 1.00 | 0.31 | 0.35 | 0.40 | 0.50 | 1.00 | 0.60 | 0.81 | 0 |
| agreement_date | core | 19 | 15 | 0.93 | 0.74 | 0.82 | 0.35 | 0.00 | 0.05 | 0.42 | 1.00 | 0.56 | 0.56 | 6 |
| effective_date | core | 18 | 15 | 1.00 | 0.83 | 0.91 | 0.38 | 0.33 | 0.33 | 0.56 | 1.00 | 0.71 | 0.71 | 6 |
| expiry_or_term | core | 15 | 16 | 0.88 | 0.93 | 0.90 | 0.78 | 0.73 | 0.73 | 0.73 | 0.94 | 0.71 | 0.71 | 9 |
| governing_law | core | 20 | 20 | 1.00 | 1.00 | 1.00 | 0.95 | 0.85 | 0.85 | 0.85 | 1.00 | 0.89 | 0.94 | 0 |
| termination_for_convenience | clause | 6 | 6 | 0.83 | 0.83 | 0.83 | 0.72 | 0.67 | 0.83 | 0.83 | 0.67 | - | - | 0 |
| cap_on_liability | clause | 12 | 5 | 1.00 | 0.42 | 0.59 | 0.26 | 0.25 | 0.33 | 0.33 | 1.00 | - | - | 2 |
| uncapped_liability | clause | 5 | 5 | 1.00 | 1.00 | 1.00 | 0.82 | 0.80 | 0.80 | 0.80 | 1.00 | - | - | 0 |
| anti_assignment | clause | 18 | 18 | 1.00 | 1.00 | 1.00 | 0.80 | 0.83 | 0.89 | 0.94 | 0.95 | - | - | 1 |
| exclusivity | clause | 7 | 14 | 0.43 | 0.86 | 0.57 | 0.64 | 0.71 | 0.86 | 0.86 | 0.94 | - | - | 1 |
| non_compete | clause | 7 | 5 | 1.00 | 0.71 | 0.83 | 0.57 | 0.57 | 0.57 | 0.57 | 1.00 | - | - | 0 |
| change_of_control | clause | 6 | 10 | 0.60 | 1.00 | 0.75 | 0.58 | 0.67 | 0.67 | 0.67 | 0.77 | - | - | 0 |
| audit_rights | clause | 10 | 10 | 0.90 | 0.90 | 0.90 | 0.65 | 0.80 | 0.80 | 0.80 | 0.93 | - | - | 1 |
| license_grant | clause | 10 | 12 | 0.83 | 1.00 | 0.91 | 0.62 | 0.80 | 0.80 | 1.00 | 1.00 | - | - | 8 |
| insurance | clause | 11 | 12 | 0.92 | 1.00 | 0.96 | 0.58 | 0.73 | 0.73 | 0.73 | 1.00 | - | - | 2 |
