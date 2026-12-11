# Simulated drift: contract_mix

- **Checked at:** 2026-12-07T01:37:16+00:00
- **Rows checked:** 2,113 (reference: 7,043)
- **Status:** `drift`
- **Drifted features:** 2 (11%): Tenure Months, Contract
- **Prediction PSI:** 0.444 (`drift`), mean probability 0.407 → 0.577

| Feature | Type | PSI | Status | Detail |
|---|---|---:|---|---|
| Contract | categorical | 0.799 | drift | p=4.82e-246 |
| Tenure Months | numeric | 0.296 | drift | mean 32.37 → 20.66 |
| Total Charges | numeric | 0.156 | warning | mean 2279.73 → 1499.07 |
| Tech Support | categorical | 0.120 | warning | p=9.87e-53 |
| Device Protection | categorical | 0.105 | warning | p=6.15e-48 |
| Online Security | categorical | 0.094 | ok | p=1.65e-41 |
| Online Backup | categorical | 0.073 | ok | p=4.32e-33 |
| Streaming TV | categorical | 0.072 | ok | p=9.31e-33 |
| Monthly Charges | numeric | 0.068 | ok | mean 64.76 → 65.37 |
| Streaming Movies | categorical | 0.063 | ok | p=1.52e-28 |
| Payment Method | categorical | 0.057 | ok | p=1.03e-24 |
| Partner | categorical | 0.040 | ok | p=1.09e-18 |
| Internet Service | categorical | 0.038 | ok | p=9.42e-16 |
| Dependents | categorical | 0.018 | ok | p=1.93e-08 |
| Paperless Billing | categorical | 0.018 | ok | p=1.33e-08 |
| Senior Citizen | categorical | 0.013 | ok | p=1.64e-07 |
| Multiple Lines | categorical | 0.010 | ok | p=6.66e-05 |
| Gender | categorical | 0.002 | ok | p=0.116 |
| Phone Service | categorical | 0.000 | ok | p=0.899 |

PSI thresholds: warning ≥ 0.1, drift ≥ 0.25. Dataset drift (retraining signal): `True`; raised when ≥ 30% of features drift or the prediction distribution drifts.
