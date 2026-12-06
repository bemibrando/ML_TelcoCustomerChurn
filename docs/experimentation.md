# Experimentation Methodology for Churn Models

## Goal

Set up a structured, reproducible workflow for developing churn models that balances technical performance, leakage risk and operational feasibility.

## Guiding principles

1. Start simple and evolve with evidence.
2. Compare models under the same experimental conditions.
3. Keep prediction separate from the business decision.
4. Treat geography as its own experimental block.
5. Keep the same pipeline backbone from the baseline to the advanced rounds.

## Validation protocol

**Stratified cross-validation with `StratifiedKFold`**

Why:
- the data is moderately imbalanced;
- we want to measure the gain from feature engineering without mixing in balancing techniques at this stage.

## Workflow overview

### Phase 1 — Initial baseline

Goal:
- measure the initial predictive signal in the data;
- compare `Dummy`, `LogisticRegression`, `MLP` and tree models;
- pick the tabular benchmark.

Expected output:
- a comparison table with `PR-AUC`, `ROC-AUC`, `Recall`, `Precision`, `F1`, timings and CV stability.

### Phase 2 — Structural feature engineering

Goal:
- add business features derived from the EDA, without mixing in the legacy score or special geographic handling.

Structural features:
- `tenure_group_ordinal`
- `tenure_log`
- `service_score`
- `contract_ordinal`
- `family_stability`
- `fiber_no_support`
- `support_gap_count`
- `payment_automatic_flag`
- `electronic_check_flag`
- `paperless_echeck_flag`
- `price_pressure_ratio`

Rules:
- `Churn Score` stays out in this phase;
- geography also stays out of this main phase.

### Phase 3 — Controlled geographic rounds

Goal:
- test the geographic signal separately through `GeoTransformer`, without rewriting the notebook or changing the production pipeline.

Available strategies:
- `drop`
- `frequency`
- `target`
- `risk_band`
- `zip_region`
- `geo_cluster`

Why this phase is separate:
- `target` and `risk_band` depend on the target;
- `zip_region` and `geo_cluster` depend on raw geographic columns;
- we want to keep the rounds comparable.

### Phase 4 — `Churn Score` ablation

Goal:
- measure separately the effect of including `Churn Score`, since it is information derived from another model.

### Phase 5 — Feature selection

Goal:
- optimise feature subsets while keeping all the logic inside the `Pipeline`.

Strategies:
- `SelectKBest` with `f_classif`
- `SelectKBest` with `mutual_info_classif`

Why:
- avoids leakage;
- keeps the selection inside each fold;
- makes it easier to compare `LogisticRegression`, `MLP` and the tree benchmark.

### Phase 6 — Tuning

Goal:
- go deeper mainly on the `MLP`, once the best technical version of the dataset is stable.

### Phase 7 — Economic evaluation with `CLTV`

Goal:
- use `CLTV` as business metadata to evaluate the financial return of the prioritisation.

Rule:
- `CLTV` is not a feature of the base flow;
- it comes in later as an economic comparison criterion.

## Experimental geographic layer

### How it works

All geography is handled in `GeoTransformer`, which controls:
- use of `City`, `Zip Code`, `Latitude` and `Longitude`;
- generation of the derived feature;
- removal of the raw geographic columns before the `preprocessor`.

### Strengths of this approach

- reduces leakage in supervised strategies;
- avoids different manual drops in each round;
- keeps the baseline and the experiments on the same pipeline skeleton;
- makes controlled tests easy, with small changes in the notebook.

### Strategies

#### `drop`
- removes all raw geography;
- serves as a comparable baseline.

#### `frequency`
- uses the observed frequency of the city;
- simple and stable;
- unsupervised.

#### `target`
- uses the mean churn rate per city with smoothing;
- default smoothing: `20`;
- reduces instability for rare cities.

#### `risk_band`
- first computes a smoothed churn rate per city;
- then bins it into `low_risk`, `mid_risk` and `high_risk`;
- easier to interpret.

Note:
- `risk_band` does not implement IV/WoE;
- it is a discretized target-based encoding with count-based shrinkage.

#### `zip_region`
- turns `Zip Code` into `Geo_Region`;
- learns the geographic centroid of each ZIP from `Latitude` and `Longitude` on the experimental training data;
- interpretable and unsupervised.

#### `geo_cluster`
- uses `Latitude` and `Longitude`;
- fits `KMeans` inside the transformer;
- picks `k` automatically with the elbow method;
- produces `Geo_Cluster`.

## Relationship with the notebook

The experimentation notebook keeps the same overall structure. The expected changes are small:
- switch strategy names;
- update the `GeoTransformer` parameters;
- keep reading the raw data so `Zip Code`, `Latitude` and `Longitude` are available.

There is no need to reorganise sections or create a parallel flow.

## Relationship with production

These new geographic strategies belong only to the experimentation layer for now.

Why:
- `make_dataset.py` is unchanged;
- the current production pipeline still runs without `Zip Code`, `Latitude` and `Longitude`;
- this keeps production stable while the geographic hypothesis is still being validated.

## Conclusion

The methodology balances experimental rigour and operational simplicity:
- first consolidate the baseline and structural FE;
- then test geography in a controlled way;
- only then move to feature selection, tuning and economic evaluation.

This order keeps the results easy to read and lowers the risk of crediting `City` for an effect that actually came from another change in the pipeline.
