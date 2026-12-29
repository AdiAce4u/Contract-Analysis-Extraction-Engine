# Pipeline Evaluation — gemini / gemini-3.5-flash-lite (train, n=20)

- **Scored docs:** 20 / 20 (errors: 0)
- **Macro Presence F1 (all 15):** 0.8097
- **Core-5 Presence F1:** 0.9639
- **Clause-10 Presence F1:** 0.7326
- **Micro Presence P / R / F1:** 0.8953 / 0.9059 / 0.9006
- **Mean Best-Span F1 (gold+):** 0.5525
- **Doc Hit Recall (exact / strict / partial):** 0.3176 / 0.3941 / 0.6824
- **Grounded Quote Rate:** 0.8844 (176/199)
- **Core Value Scoring (master_clauses.csv):** exact=0.679 | mean_F1=0.736 (support=81)
- **Numeric/Date Conflicts Blocked:** 21

| Field | Group | Pos | Pred+ | P | R | F1 | Span F1 | Exact | Strict | Partial | Grounded | ValExact | ValF1 | Conflicts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parties | core | 20 | 20 | 1.00 | 1.00 | 1.00 | 0.14 | 0.00 | 0.00 | 0.15 | 0.84 | 0.55 | 0.67 | 0 |
| agreement_date | core | 19 | 17 | 1.00 | 0.89 | 0.94 | 0.47 | 0.00 | 0.05 | 0.89 | 0.94 | 0.89 | 0.89 | 0 |
| effective_date | core | 17 | 16 | 1.00 | 0.94 | 0.97 | 0.42 | 0.06 | 0.12 | 0.76 | 1.00 | 0.88 | 0.88 | 6 |
| expiry_or_term | core | 15 | 16 | 0.94 | 1.00 | 0.97 | 0.85 | 0.67 | 0.73 | 0.73 | 0.94 | 0.20 | 0.20 | 6 |
| governing_law | core | 17 | 15 | 1.00 | 0.88 | 0.94 | 0.80 | 0.65 | 0.65 | 0.65 | 1.00 | 0.71 | 0.84 | 0 |
| termination_for_convenience | clause | 10 | 9 | 1.00 | 0.90 | 0.95 | 0.63 | 0.30 | 0.40 | 0.80 | 0.89 | - | - | 0 |
| cap_on_liability | clause | 12 | 9 | 1.00 | 0.75 | 0.86 | 0.40 | 0.33 | 0.42 | 0.67 | 0.80 | - | - | 0 |
| uncapped_liability | clause | 4 | 6 | 0.50 | 0.75 | 0.60 | 0.50 | 0.50 | 0.50 | 0.50 | 1.00 | - | - | 1 |
| anti_assignment | clause | 16 | 17 | 0.88 | 0.94 | 0.91 | 0.64 | 0.44 | 0.56 | 0.75 | 0.95 | - | - | 1 |
| exclusivity | clause | 6 | 10 | 0.40 | 0.67 | 0.50 | 0.52 | 0.00 | 0.33 | 0.50 | 0.85 | - | - | 1 |
| non_compete | clause | 1 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | - | 0 |
| change_of_control | clause | 3 | 4 | 0.75 | 1.00 | 0.86 | 0.70 | 0.67 | 0.67 | 0.67 | 0.60 | - | - | 1 |
| audit_rights | clause | 10 | 11 | 0.82 | 0.90 | 0.86 | 0.61 | 0.60 | 0.70 | 0.80 | 0.87 | - | - | 0 |
| license_grant | clause | 12 | 14 | 0.86 | 1.00 | 0.92 | 0.76 | 0.33 | 0.50 | 0.92 | 0.75 | - | - | 5 |
| insurance | clause | 8 | 8 | 0.88 | 0.88 | 0.88 | 0.60 | 0.50 | 0.62 | 0.88 | 0.80 | - | - | 0 |
