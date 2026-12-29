# Baseline Evaluation — gemini / gemini-3.5-flash-lite (val, n=20)

- **Scored docs:** 20 / 20 (errors: 0)
- **Macro Presence F1 (all 15):** 0.8552
- **Core-5 Presence F1:** 0.9132
- **Clause-10 Presence F1:** 0.8261
- **Micro Presence P / R / F1:** 0.9394 / 0.8424 / 0.8883
- **Mean Best-Span F1 (gold+):** 0.5737
- **Doc Hit Recall (exact / strict / partial):** 0.4946 / 0.5652 / 0.6685
- **Grounded Quote Rate:** 0.962 (228/237)
- **Core Value Scoring (master_clauses.csv):** exact=0.506 | mean_F1=0.6069 (support=83)
- **Numeric/Date Conflicts Blocked:** 53

| Field | Group | Pos | Pred+ | P | R | F1 | Span F1 | Exact | Strict | Partial | Grounded | ValExact | ValF1 | Conflicts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parties | core | 20 | 20 | 1.00 | 1.00 | 1.00 | 0.46 | 0.55 | 0.60 | 0.85 | 1.00 | 0.15 | 0.40 | 0 |
| agreement_date | core | 19 | 14 | 0.93 | 0.68 | 0.79 | 0.65 | 0.58 | 0.58 | 0.58 | 1.00 | 0.56 | 0.56 | 6 |
| effective_date | core | 18 | 14 | 1.00 | 0.78 | 0.88 | 0.54 | 0.39 | 0.44 | 0.61 | 1.00 | 0.57 | 0.57 | 4 |
| expiry_or_term | core | 15 | 16 | 0.88 | 0.93 | 0.90 | 0.58 | 0.27 | 0.47 | 0.67 | 0.94 | 0.79 | 0.79 | 10 |
| governing_law | core | 20 | 20 | 1.00 | 1.00 | 1.00 | 0.59 | 0.30 | 0.35 | 0.35 | 1.00 | 0.58 | 0.75 | 0 |
| termination_for_convenience | clause | 6 | 5 | 1.00 | 0.83 | 0.91 | 0.72 | 0.67 | 0.83 | 0.83 | 1.00 | - | - | 0 |
| cap_on_liability | clause | 12 | 5 | 1.00 | 0.42 | 0.59 | 0.24 | 0.33 | 0.42 | 0.42 | 1.00 | - | - | 2 |
| uncapped_liability | clause | 5 | 4 | 1.00 | 0.80 | 0.89 | 0.50 | 0.40 | 0.40 | 0.60 | 1.00 | - | - | 0 |
| anti_assignment | clause | 18 | 18 | 1.00 | 1.00 | 1.00 | 0.84 | 0.78 | 0.83 | 1.00 | 0.91 | - | - | 1 |
| exclusivity | clause | 7 | 10 | 0.60 | 0.86 | 0.71 | 0.56 | 0.57 | 0.71 | 0.71 | 0.92 | - | - | 2 |
| non_compete | clause | 7 | 3 | 1.00 | 0.43 | 0.60 | 0.34 | 0.29 | 0.43 | 0.43 | 1.00 | - | - | 0 |
| change_of_control | clause | 6 | 7 | 0.71 | 0.83 | 0.77 | 0.61 | 0.67 | 0.67 | 0.83 | 0.86 | - | - | 0 |
| audit_rights | clause | 10 | 10 | 0.90 | 0.90 | 0.90 | 0.64 | 0.60 | 0.70 | 0.80 | 0.85 | - | - | 1 |
| license_grant | clause | 10 | 10 | 1.00 | 1.00 | 1.00 | 0.70 | 0.60 | 0.70 | 0.90 | 0.95 | - | - | 24 |
| insurance | clause | 11 | 9 | 1.00 | 0.82 | 0.90 | 0.49 | 0.55 | 0.55 | 0.55 | 0.92 | - | - | 3 |
