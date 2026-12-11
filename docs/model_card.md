# Model Card - Churn Prediction MLP Optuna

## Model Description

**Name:** MLP Optuna for Churn Prediction  
**Version:** 2.0.0  
**Type:** Binary classification (`churn = 1` / `no churn = 0`)  
**Framework:** PyTorch + Scikit-Learn + MLflow  
**Status:** Production candidate, retrained without `Churn Score` (2026-12-06)  
**Artifact:** `models/production/mlp_optuna/model.pkl` (built by `make train`)

### What changed in 2.0.0

Version 1.1 used `Churn Score` (the output of IBM's own churn model) as an input. That column
explained about 0.26 of its 0.94 PR-AUC, and the API never received it: the feature step filled
it with 0, so the served model flagged **no** customer as churn. Version 2.0 is re-tuned with
Optuna without `Churn Score`, the threshold is re-optimised for ROI, and a missing kept column
now raises an error instead of being filled silently. The comparison is reproducible with
`scripts/churn_score_leakage_check.py`.

The v1.1 analysis was consolidated in [03_mvp_model.ipynb](../notebooks/03_mvp_model.ipynb);
that notebook still reflects v1.1 and needs a re-run.

> Run IDs are environment-specific. Run `make experiments` (or the Optuna → threshold → `make train`
> chain) to produce your own runs.

---

## Intended Use

**Primary goal:** identify telecom customers with a high risk of cancelling so retention campaigns can prioritise them.

**Intended users:**
- CRM teams
- Marketing
- Customer Success
- Retention operations

**Out of scope:**
- Churn prediction in other industries without retraining
- High-impact automated decisions without human oversight
- Use as the only criterion to deny service, credit or benefits

---

## Data and Features

**Dataset:** Telco Customer Churn - IBM (`data/raw/Telco_customer_churn.xlsx`)  
**Cleaned data:** `data/interim/telecom_clean.csv`  
**Total size:** 7,043 records  
**Positive class:** roughly 26% churners  
**Holdout:** fixed split, rebuilt from the artifacts logged in MLflow

The final pipeline uses:
- feature engineering from the final round (`round 4`)
- `GeoTransformer(strategy="drop")`
- `ColumnTransformer` with `OneHotEncoder` for categorical columns
- `SelectKBest(f_classif)` for supervised feature selection
- `StandardScaler(with_mean=False)`
- the `MLPClassifierWrapper` wrapper

**Excluded inputs:** `Churn Score` (another model's output; leakage), `Churn Reason` and
`Churn Label` (post-event), geography (`GeoTransformer(strategy="drop")`). `CLTV` is economic
metadata for the threshold analysis, not a feature.

**Final number of selected features:** `44`

Notable selected features:
- `Senior Citizen`
- `Partner`
- `Dependents`
- `Contract`
- `Tenure Months`
- `Monthly Charges`
- `Total Charges`
- `service_score`
- `Support_Gap_Count`
- `Price_Pressure_Ratio`

`Gender` was not kept in the final pipeline. During EDA and feature selection it showed low explanatory variability and low relative predictive power for churn.

---

## Architecture and Hyperparameters

### Final model selected by Optuna

- `selector__k = 44`
- `model__activation = tanh`
- `model__hidden_dim = 40`
- `model__dropout = 0.3`
- `model__lr = 0.000429`
- `model__weight_decay = 1e-5`
- `model__batch_size = 112`

Best of 50 Optuna trials (trial 39), maximising mean CV PR-AUC.

### Fixed wrapper parameters in the final pipeline

- `max_epochs = 80`
- `patience = 16`
- `min_delta = 1e-3`
- `val_size = 0.15`
- `random_state = 42`
- `production threshold = 0.21`

### Economic criterion used in notebook 03

- `activation_cost = BRL 50`
- `retention_rate = 0.10`

The production threshold is not `0.5`. `run_threshold_optimization` picks the threshold that
maximises campaign ROI on out-of-fold predictions: `0.21`. At that point the campaign contacts
about 62% of customers to reach 96% of churners. If contact capacity is limited, raise the
threshold and accept a lower recall (see "Economic Logic").

---

## Model Performance

### Development (cross-validation / OOF)

Best `MLP Optuna` configuration, 5-fold stratified CV on the training split (recall, precision
and F1 at threshold 0.5):

| Metric | v2.0 (no `Churn Score`) | v1.1 (with `Churn Score`) |
|---|---:|---:|
| Mean PR-AUC | 0.686 ± 0.013 | 0.940 |
| Mean ROC-AUC | 0.862 ± 0.007 | 0.976 |
| Mean recall | 0.811 | 0.927 |
| Mean precision | 0.541 | 0.780 |
| Mean F1 | 0.649 | 0.847 |

The v1.1 numbers are not achievable in production, because `Churn Score` is not available at
prediction time.

### Final validation and production

To estimate generalisation, the final configuration was fitted on the training split (70%) only
and evaluated on the untouched 30% holdout (2,113 customers):

| Metric | Holdout |
|---|---:|
| PR-AUC | 0.671 |
| ROC-AUC | 0.854 |
| Recall @ 0.21 | 0.955 |
| Precision @ 0.21 | 0.410 |
| F1 @ 0.21 | 0.574 |
| Share of customers contacted @ 0.21 | 61.9% |

The served artifact (`make train`) is then refitted on all 7,043 customers, so it has no
holdout of its own. Scoring with only the columns the API sends gives identical probabilities.

---

## Economic Logic

While consolidating notebook 03, the economic evaluation was reworked to use **cost per contact** instead of a fixed total campaign cost.

Assumptions:
- `activation_cost = BRL 50`
- `retention_rate = 10%`

Main components:
- `VR`: value at risk
- `Vrec`: recovered value
- `VP`: loss from missed churners
- `VD`: waste on false positives
- `IEL`: net economic impact
- `ROI`: return on the total contact cost

This change mattered: with a fixed campaign cost, artificially low thresholds looked optimal only because the fixed cost was diluted.

At the v2.0 threshold (`0.21`, out-of-fold on the training split): `ROI = 1.27`,
`IEL = 192,390`, total contact cost `151,850`, `TP = 1,252`, `FP = 1,785`, `FN = 56`. For
comparison, v1.1 reported `ROI = 3.90`, but only because of `Churn Score`.

---

## Economic Ablation

An economic ablation weighted the training data by `CLTV` through `sample_weight`, to bring the statistical objective closer to the campaign's financial objective.

Scenarios compared:
- plain `p`, no `CLTV` weighting
- `p` weighted by `CLTV` during training

For the `MLP Optuna`, the weighted scenario did not bring enough gain in the tested context and lowered the main economic indicators compared with the plain scenario.

In the unweighted scenario, the v1.1 `MLP Optuna` (with `Churn Score`) reached:
- `IEL = 329343.52`
- `ROI = 2.52`

Methodological conclusion:

> Weighting the training data by `CLTV` was tested as a way to align the statistical and economic objectives, but it brought no gain for the `MLP Optuna`: it raised the cost of missed churners (`VP`) and lowered the final return of the strategy.

The MVP candidate therefore keeps unweighted training, and the weighted test is recorded as a documented economic ablation.

---

## Fairness, Limitations and Known Biases

### Scope of the analysis

The fairness analysis ran on the `holdout`, comparing groups by:
- `Senior Citizen`
- `Partner`
- `Dependents`
- `Contract`

An auxiliary comparison at `threshold = 0.5` showed similar gaps, which suggests the gaps were not created only by the choice of the final threshold.

### v2.0 holdout results (threshold 0.21)

| Group | n | Selection rate | Recall | FPR |
|---|---:|---:|---:|---:|
| Senior Citizen = No | 1,765 | 0.574 | 0.946 | 0.461 |
| Senior Citizen = Yes | 348 | 0.845 | 0.980 | 0.742 |
| Partner = No | 1,083 | 0.762 | 0.975 | 0.657 |
| Partner = Yes | 1,030 | 0.468 | 0.921 | 0.357 |
| Dependents = No | 1,632 | 0.737 | 0.968 | 0.628 |
| Dependents = Yes | 481 | 0.216 | **0.784** | 0.169 |
| Contract = Month-to-month | 1,171 | 0.918 | 0.980 | 0.873 |
| Contract = One year | 439 | 0.428 | 0.849 | 0.370 |
| Contract = Two year | 503 | 0.087 | **0.417** | 0.079 |

The pattern from v1.1 holds: customers **with dependents** have lower recall (0.78 vs 0.97), and
the model misses most churners on **two-year contracts** (recall 0.42). The low threshold also
gives high false-positive rates for month-to-month and senior customers, which matters for
contact fatigue rather than for missed churners. The detailed metrics below are from v1.1 and
are kept for history.

### Main findings (v1.1)

#### 1. Gender

- `Gender` was not selected among the final features.
- In the EDA and the IV analysis it showed low predictive relevance.
- This reduces explicit dependence on a sensitive attribute in the final pipeline.

**Important:** leaving `Gender` out of the model does not guarantee the absence of bias. The model can still reproduce indirect effects through proxies or combinations of other variables.

#### 2. Senior Citizen

At the final threshold on the holdout, the `Senior Citizen` gaps were moderate:
- `demographic_parity_difference = 0.2034`
- `equalized_odds_difference = 0.0520`
- `equalized_odds_ratio = 0.7061`

Reading:
- campaign exposure differed between the groups
- the `recall` gap was fairly small
- there was not enough evidence to require immediate mitigation

**Recommended handling:** recurring monitoring in production.

#### 3. Partner

Observed results:
- `demographic_parity_difference = 0.2059`
- `equalized_odds_difference = 0.1131`
- `equalized_odds_ratio = 0.4100`

Reading:
- there is a relevant difference in `selection_rate` and `FPR`
- per-group `F1` stayed similar

**Recommended interpretation:** a secondary subgroup-performance alert, closer to operational segmentation than to a priority regulatory fairness issue.

#### 4. Dependents

This was the most sensitive point of the analysis:
- `demographic_parity_difference = 0.3296`
- `equalized_odds_difference = 0.2127`
- `equalized_odds_ratio = 0.2415`

Reading:
- the `Dependents = Yes` group had lower recall
- its false-negative rate was materially higher
- the model is more likely to miss churners in this segment

**Interpretation:** this is the main operational bias observed in the current model.  
**MVP decision:** document it as a known limitation and open a follow-up investigation, with no immediate mitigation in this release.

#### 5. Contract

Observed results:
- `demographic_parity_difference = 0.5221`
- `equalized_odds_difference = 0.3051`
- `equalized_odds_ratio = 0.0732`

Reading:
- the gaps between `Month-to-month`, `One year` and `Two year` are very large
- performance varies a lot by contract type

**Correct interpretation:** treat this mainly as performance heterogeneity across business segments, not as classic sensitive-attribute fairness.

### Fairness limitations

1. **No fairness-aware mitigation in this release.**  
   The model went to serialization and rollout with the gaps documented, but without per-group thresholds, reranking or fairness-aware techniques.

2. **The main operational limitation is in `Dependents`.**  
   The `Yes` group was more exposed to false negatives on the holdout.

3. **`Contract` showed strong performance heterogeneity.**  
   Although it is not a classic sensitive attribute, it can lead to unbalanced campaign responses by contract profile.

4. **`Senior Citizen` needs continuous monitoring.**  
   The observed gap did not justify immediate mitigation, but it should not be ignored.

5. **The final threshold was optimised for an economic criterion.**  
   This aligns the campaign policy better with the business, but can shift selection trade-offs between groups.

### Future work

Next iterations can investigate:
- fairness-aware post-processing
- reranking by expected value with fairness constraints
- per-group thresholds, in experiments only
- a review of proxies and feature engineering
- per-subgroup economic metrics in production

---

## Failure Scenarios

| Scenario | Effect | Recommended mitigation |
|---|---|---|
| Input data with the wrong schema | prediction error or inconsistent inference | validate the schema before inference |
| Distribution drift | drop in recall, precision and ROI | monitor PSI and retrain when needed |
| CLTV outside the expected distribution | degraded economic reading | review CLTV limits and validation in production |
| Heterogeneity across groups | uneven behaviour by segment | monitor fairness and per-subgroup metrics |
| Deserialization in an untrusted environment | risk of arbitrary code execution with `cloudpickle` | load the model only in a controlled environment; consider `skops` later |

---

## Monitoring Plan

### Recommended metrics

| Metric | Frequency | Suggested action |
|---|---|---|
| PR-AUC / ROC-AUC | weekly or every two weeks | investigate persistent degradation |
| Recall | weekly | review the threshold or drift if it drops materially |
| ROI / IEL | per campaign | recalibrate the contact policy if the return drops |
| Selection rate per group | monthly | compare with the rollout baseline |
| FNR by `Dependents` | monthly | high-priority monitoring |
| Equalized odds by `Senior Citizen` | monthly | keep tracking |
| PSI of the main features | monthly | trigger retraining if drift is relevant |

### Short playbook

1. Check input drift.
2. Compare technical and economic metrics with the production baseline run.
3. Review fairness by `Dependents`, `Senior Citizen` and `Contract`.
4. Re-evaluate the threshold if the churn pattern or the contact cost changes.

---

## Technical Information

- **Origin:** POS MLE - Tech Challenge Phase 1, extended in this repository
- **Consolidation notebook:** [03_mvp_model.ipynb](../notebooks/03_mvp_model.ipynb)
- **Tuning config:** `config/experiments/optuna_mlp.yaml` → `config/best_mlp_params.yaml` →
  `config/best_mlp_threshold_params.yaml` → `make train`
- **Serialization format:** `joblib` locally; `mlflow.sklearn` with `cloudpickle` in MLflow runs
- **Production threshold:** `0.21`
- **Last updated:** `2026-12-06`
- **Maintainer:** Bianca Emi (ML Engineer)
