# Simulated drift: fiber_migration

- **Checked at:** 2026-12-07T01:37:16+00:00
- **Rows checked:** 2,113 (reference: 7,043)
- **Status:** `warning`
- **Drifted features:** 0 (0%): none
- **Prediction PSI:** 0.010 (`ok`), mean probability 0.407 → 0.429

| Feature | Type | PSI | Status | Detail |
|---|---|---:|---|---|
| Internet Service | categorical | 0.171 | warning | p=5.29e-68 |
| Monthly Charges | numeric | 0.041 | ok | mean 64.76 → 67.81 |
| Total Charges | numeric | 0.004 | ok | mean 2279.73 → 2228.26 |
| Tenure Months | numeric | 0.003 | ok | mean 32.37 → 32.14 |
| Streaming TV | categorical | 0.002 | ok | p=0.149 |
| Multiple Lines | categorical | 0.001 | ok | p=0.453 |
| Phone Service | categorical | 0.001 | ok | p=0.352 |
| Device Protection | categorical | 0.001 | ok | p=0.585 |
| Tech Support | categorical | 0.001 | ok | p=0.738 |
| Online Backup | categorical | 0.000 | ok | p=0.763 |
| Streaming Movies | categorical | 0.000 | ok | p=0.791 |
| Online Security | categorical | 0.000 | ok | p=0.929 |
| Gender | categorical | 0.000 | ok | p=0.811 |
| Partner | categorical | 0.000 | ok | p=0.828 |
| Contract | categorical | 0.000 | ok | p=0.95 |
| Dependents | categorical | 0.000 | ok | p=0.841 |
| Payment Method | categorical | 0.000 | ok | p=0.987 |
| Senior Citizen | categorical | 0.000 | ok | p=0.855 |
| Paperless Billing | categorical | 0.000 | ok | p=0.9 |

PSI thresholds: warning ≥ 0.1, drift ≥ 0.25. Dataset drift (retraining signal): `False`; raised when ≥ 30% of features drift or the prediction distribution drifts.
