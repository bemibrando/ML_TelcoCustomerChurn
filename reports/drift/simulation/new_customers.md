# Simulated drift: new_customers

- **Checked at:** 2026-12-07T01:37:16+00:00
- **Rows checked:** 2,113 (reference: 7,043)
- **Status:** `drift`
- **Drifted features:** 2 (11%): Tenure Months, Total Charges
- **Prediction PSI:** 0.232 (`warning`), mean probability 0.407 → 0.556

| Feature | Type | PSI | Status | Detail |
|---|---|---:|---|---|
| Tenure Months | numeric | 0.756 | drift | mean 32.37 → 15.17 |
| Total Charges | numeric | 0.595 | drift | mean 2279.73 → 1014.13 |
| Contract | categorical | 0.216 | warning | p=8.56e-87 |
| Monthly Charges | numeric | 0.123 | warning | mean 64.76 → 58.42 |
| Streaming TV | categorical | 0.098 | ok | p=9.71e-41 |
| Device Protection | categorical | 0.097 | ok | p=4.56e-39 |
| Payment Method | categorical | 0.090 | ok | p=1.19e-38 |
| Multiple Lines | categorical | 0.081 | ok | p=2.85e-35 |
| Partner | categorical | 0.069 | ok | p=1.36e-31 |
| Online Backup | categorical | 0.067 | ok | p=1.88e-27 |
| Online Security | categorical | 0.059 | ok | p=1.34e-23 |
| Tech Support | categorical | 0.055 | ok | p=4.99e-22 |
| Streaming Movies | categorical | 0.053 | ok | p=1.69e-22 |
| Dependents | categorical | 0.015 | ok | p=6.33e-07 |
| Internet Service | categorical | 0.003 | ok | p=0.0557 |
| Gender | categorical | 0.002 | ok | p=0.0727 |
| Paperless Billing | categorical | 0.001 | ok | p=0.479 |
| Senior Citizen | categorical | 0.000 | ok | p=0.813 |
| Phone Service | categorical | 0.000 | ok | p=0.895 |

PSI thresholds: warning ≥ 0.1, drift ≥ 0.25. Dataset drift (retraining signal): `False`; raised when ≥ 30% of features drift or the prediction distribution drifts.
