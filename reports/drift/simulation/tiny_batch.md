# Simulated drift: tiny_batch

- **Checked at:** 2026-12-07T01:37:16+00:00
- **Rows checked:** 50 (reference: 7,043)
- **Status:** `insufficient_data`
- **Drifted features:** 1 (5%): Total Charges
- **Prediction PSI:** 0.207 (`warning`), mean probability 0.407 → 0.396

| Feature | Type | PSI | Status | Detail |
|---|---|---:|---|---|
| Total Charges | numeric | 0.267 | drift | mean 2279.73 → 2751.92 |
| Tenure Months | numeric | 0.148 | warning | mean 32.37 → 34.58 |
| Monthly Charges | numeric | 0.096 | ok | mean 64.76 → 70.87 |
| Online Backup | categorical | 0.091 | ok | p=0.249 |
| Internet Service | categorical | 0.081 | ok | p=0.32 |
| Device Protection | categorical | 0.081 | ok | p=0.32 |
| Online Security | categorical | 0.075 | ok | p=0.368 |
| Streaming Movies | categorical | 0.071 | ok | p=0.406 |
| Streaming TV | categorical | 0.069 | ok | p=0.425 |
| Tech Support | categorical | 0.069 | ok | p=0.429 |
| Payment Method | categorical | 0.056 | ok | p=0.591 |
| Multiple Lines | categorical | 0.035 | ok | p=0.658 |
| Phone Service | categorical | 0.019 | ok | p=0.677 |
| Paperless Billing | categorical | 0.010 | ok | p=0.788 |
| Gender | categorical | 0.008 | ok | p=0.816 |
| Dependents | categorical | 0.005 | ok | p=0.886 |
| Contract | categorical | 0.001 | ok | p=0.998 |
| Partner | categorical | 0.000 | ok | p=0.997 |
| Senior Citizen | categorical | 0.000 | ok | p=0.997 |

PSI thresholds: warning ≥ 0.1, drift ≥ 0.25. Dataset drift (retraining signal): `False`; raised when ≥ 30% of features drift or the prediction distribution drifts.
