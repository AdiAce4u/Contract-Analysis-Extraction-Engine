# Baseline Evaluation — gemini / gemini-3.5-flash-lite (train, n=20)

- **Scored docs:** 20 / 20 (errors: 0)
- **Macro Presence F1 (all 15):** 0.7984
- **Core-5 Presence F1:** 0.9520
- **Clause-10 Presence F1:** 0.7215
- **Micro Presence P / R / F1:** 0.9202 / 0.8824 / 0.9009
- **Mean Best-Span F1 (gold+):** 0.6325
- **Doc Hit Recall (exact / strict / partial):** 0.5529 / 0.6471 / 0.7647
- **Grounded Quote Rate:** 0.9883 (253/256)
- **Core Value Scoring (master_clauses.csv):** exact=0.4756 | mean_F1=0.5909 (support=82)
- **Numeric/Date Conflicts Blocked:** 36

| Field | Group | Pos | Pred+ | P | R | F1 | Span F1 | Exact | Strict | Partial | Grounded | ValExact | ValF1 | Conflicts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parties | core | 20 | 20 | 1.00 | 1.00 | 1.00 | 0.42 | 0.50 | 0.65 | 0.80 | 1.00 | 0.20 | 0.43 | 0 |
| agreement_date | core | 19 | 16 | 0.94 | 0.79 | 0.86 | 0.78 | 0.74 | 0.79 | 0.79 | 1.00 | 0.68 | 0.68 | 0 |
| effective_date | core | 17 | 16 | 1.00 | 0.94 | 0.97 | 0.73 | 0.71 | 0.71 | 0.82 | 1.00 | 0.87 | 0.87 | 3 |
| expiry_or_term | core | 15 | 15 | 0.93 | 0.93 | 0.93 | 0.62 | 0.47 | 0.53 | 0.80 | 0.95 | 0.18 | 0.18 | 7 |
| governing_law | core | 17 | 17 | 1.00 | 1.00 | 1.00 | 0.77 | 0.59 | 0.65 | 0.65 | 1.00 | 0.41 | 0.70 | 0 |
| termination_for_convenience | clause | 10 | 7 | 1.00 | 0.70 | 0.82 | 0.50 | 0.30 | 0.30 | 0.60 | 1.00 | - | - | 3 |
| cap_on_liability | clause | 12 | 7 | 1.00 | 0.58 | 0.74 | 0.34 | 0.50 | 0.50 | 0.58 | 0.91 | - | - | 0 |
| uncapped_liability | clause | 4 | 5 | 0.40 | 0.50 | 0.44 | 0.23 | 0.00 | 0.25 | 0.25 | 1.00 | - | - | 1 |
| anti_assignment | clause | 16 | 18 | 0.89 | 1.00 | 0.94 | 0.76 | 0.56 | 0.75 | 0.88 | 1.00 | - | - | 1 |
| exclusivity | clause | 6 | 6 | 0.50 | 0.50 | 0.50 | 0.34 | 0.00 | 0.33 | 0.33 | 1.00 | - | - | 0 |
| non_compete | clause | 1 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | - | - | 0 |
| change_of_control | clause | 3 | 4 | 0.75 | 1.00 | 0.86 | 0.74 | 1.00 | 1.00 | 1.00 | 1.00 | - | - | 1 |
| audit_rights | clause | 10 | 11 | 0.91 | 1.00 | 0.95 | 0.71 | 0.70 | 0.80 | 0.90 | 1.00 | - | - | 2 |
| license_grant | clause | 12 | 13 | 0.92 | 1.00 | 0.96 | 0.88 | 0.75 | 0.83 | 1.00 | 1.00 | - | - | 18 |
| insurance | clause | 8 | 8 | 1.00 | 1.00 | 1.00 | 0.66 | 0.50 | 0.75 | 1.00 | 0.93 | - | - | 0 |
