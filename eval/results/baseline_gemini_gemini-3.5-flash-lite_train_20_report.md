# Baseline Evaluation — gemini / gemini-3.5-flash-lite (train, n=20)

- **Scored docs:** 20 / 20 (errors: 0)
- **Macro Presence F1 (all 15):** 0.8042
- **Core-5 Presence F1:** 0.9818
- **Clause-10 Presence F1:** 0.7153
- **Micro Presence P / R / F1:** 0.9313 / 0.9313 / 0.9313
- **Mean Best-Span F1 (gold+):** 0.6534
- **Doc Hit Recall (exact / strict / partial):** 0.4500 / 0.6125 / 0.7438
- **Grounded Quote Rate:** 0.9299 (199/214)
- **Numeric/Date Conflicts Blocked:** 44

| Field | Group | Pos | Pred+ | P | R | F1 | Span F1 | Exact | Strict | Partial | Grounded | Conflicts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parties | core | 20 | 20 | 1.00 | 1.00 | 1.00 | 0.45 | 0.40 | 0.60 | 0.85 | 0.98 | 0 |
| agreement_date | core | 19 | 19 | 1.00 | 1.00 | 1.00 | 0.88 | 0.68 | 0.74 | 0.89 | 1.00 | 3 |
| effective_date | core | 18 | 15 | 1.00 | 0.83 | 0.91 | 0.68 | 0.56 | 0.61 | 0.72 | 1.00 | 1 |
| expiry_or_term | core | 17 | 17 | 1.00 | 1.00 | 1.00 | 0.68 | 0.29 | 0.35 | 0.65 | 0.94 | 8 |
| governing_law | core | 17 | 17 | 1.00 | 1.00 | 1.00 | 0.63 | 0.41 | 0.53 | 0.53 | 1.00 | 0 |
| termination_for_convenience | clause | 7 | 8 | 0.88 | 1.00 | 0.93 | 0.79 | 0.43 | 0.43 | 0.43 | 1.00 | 7 |
| cap_on_liability | clause | 8 | 6 | 1.00 | 0.75 | 0.86 | 0.51 | 0.38 | 0.75 | 0.75 | 0.89 | 5 |
| uncapped_liability | clause | 3 | 2 | 0.50 | 0.33 | 0.40 | 0.09 | 0.00 | 0.00 | 0.00 | 1.00 | 0 |
| anti_assignment | clause | 16 | 16 | 1.00 | 1.00 | 1.00 | 0.74 | 0.56 | 0.75 | 0.88 | 0.94 | 1 |
| exclusivity | clause | 4 | 6 | 0.50 | 0.75 | 0.60 | 0.45 | 0.50 | 0.75 | 0.75 | 1.00 | 0 |
| non_compete | clause | 2 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | 0 |
| change_of_control | clause | 3 | 4 | 0.50 | 0.67 | 0.57 | 0.54 | 0.33 | 0.67 | 0.67 | 0.80 | 0 |
| audit_rights | clause | 8 | 9 | 0.89 | 1.00 | 0.94 | 0.77 | 0.62 | 1.00 | 1.00 | 0.83 | 1 |
| license_grant | clause | 10 | 12 | 0.83 | 1.00 | 0.91 | 0.83 | 0.40 | 0.70 | 1.00 | 0.75 | 17 |
| insurance | clause | 8 | 9 | 0.89 | 1.00 | 0.94 | 0.59 | 0.25 | 0.62 | 0.75 | 0.82 | 1 |
