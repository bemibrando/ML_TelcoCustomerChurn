# Model Card - Churn Prediction MLP Optuna

## Model Description

**Name:** MLP Optuna for Churn Prediction  
**Version:** 1.1.0  
**Type:** Binary classification (`churn = 1` / `no churn = 0`)  
**Framework:** PyTorch + Scikit-Learn + MLflow  
**Status:** Production candidate serialized in MLflow  
**Model URI:** `runs:/71b3084f4c444df4a2470992a83cbe92/model`

The final model was consolidated in the notebook [03_mvp_model.ipynb](../notebooks/03_mvp_model.ipynb), with serialization logged in the `tc-f1-nb03-MLP-production-performance` experiment.

> The run IDs in this card come from the original training environment. After cloning, run
> `make setup` to produce and register your own runs; the IDs will differ.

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
- `model__hidden_dim = 54`
- `model__dropout = 0.3`
- `model__lr = 0.000718278415521642`
- `model__weight_decay = 0.0`
- `model__batch_size = 128`

### Fixed wrapper parameters in the final pipeline

- `max_epochs = 80`
- `patience = 16`
- `min_delta = 1e-3`
- `val_size = 0.15`
- `random_state = 42`
- `production threshold = 0.35`

### Economic criterion used in notebook 03

- `activation_cost = BRL 50`
- `retention_rate = 0.10`

The production threshold did not stay at `0.5`. It was explicitly set to `0.35` in the final serialization step to reflect the decision policy chosen for rollout.

---

## Model Performance

### Development (cross-validation / OOF)

Best `MLP Optuna` configuration found during tuning:

| Metric | Value |
|---|---:|
| Mean PR-AUC | 0.9401 |
| Mean ROC-AUC | 0.9763 |
| Mean recall | 0.9273 |
| Mean precision | 0.7803 |
| Mean F1 | 0.8469 |
| Mean fit time (s) | 2.6048 |
| Mean score time (s) | 0.0285 |

### Final validation and production

The production candidate was:
- refitted on the whole `train_val`
- evaluated on `X_test`
- serialized in MLflow with `threshold = 0.35`

The final holdout metrics and related artifacts were logged in MLflow in the model serialization run and in the `holdout_evaluation`, `shap` and `fairness` runs of the `tc-f1-nb03-MLP-production-performance` experiment.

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

---

## Economic Ablation

An economic ablation weighted the training data by `CLTV` through `sample_weight`, to bring the statistical objective closer to the campaign's financial objective.

Scenarios compared:
- plain `p`, no `CLTV` weighting
- `p` weighted by `CLTV` during training

For the `MLP Optuna`, the weighted scenario did not bring enough gain in the tested context and lowered the main economic indicators compared with the plain scenario.

In the unweighted scenario, the `MLP Optuna` reached:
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

### Main findings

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
- **Upstream Optuna MLP run:** `3132d9b960c947afa75163c1ca0679b8`
- **Production serialization run:** `71b3084f4c444df4a2470992a83cbe92`
- **Serialization format:** `mlflow.sklearn` with `cloudpickle`
- **Production threshold:** `0.35`
- **Last updated:** `2026-05-02`
- **Maintainer:** Bianca Emi (ML Engineer)
