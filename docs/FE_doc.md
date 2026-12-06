# Feature Engineering Strategy

## Goal

Standardise the experimentation feature-engineering layer around `scikit-learn`-compatible `transformers`, keeping rounds comparable and reducing leakage by wrapping all the logic inside the `Pipeline`.

## Architectural decision

We use three separate blocks:

1. `FeatureEngineerTransformer`
2. `GeoTransformer`
3. `MLPEmbedding` as a future step for the neural path

Each block solves a different problem:

- `FeatureEngineerTransformer` holds the tabular business rules;
- `GeoTransformer` holds only the experimental geographic strategies;
- `MLPEmbedding` stays separate because an embedding is not just an encoding: it is a representation learned by the network.

## 1. FeatureEngineerTransformer

### Role

Hold the deterministic tabular features that do not depend on target statistics.

### Rationale

This transformer guarantees the same transformation is applied in training, cross-validation and experimental inference, instead of spreading the logic across the notebook, scripts and config.

### Features covered

- `drop_churn_score`
- `engagement_score`
- `tenure_group_ordinal`
- `tenure_log`
- `contract_ordinal`
- `family_stability`
- `fiber_no_support`
- `support_gap_count`
- `payment_automatic_flag`
- `electronic_check_flag`
- `paperless_echeck_flag`
- `price_pressure_ratio`

### Important rules

- `CLTV` is not part of the transformer.
  Rationale: it stays as business metadata, not as a feature of the base flow.

- Geography is not part of the general transformer.
  Rationale: `City`, `Zip Code`, `Latitude` and `Longitude` are handled separately in `GeoTransformer`.

- `Tenure_Group` is generated directly in ordinal form.
  Mapping: `new=2`, `mid=1`, `loyal=0`.

## 2. GeoTransformer

### Role

Hold the experimental geographic layer, controlling both the use of the raw columns and the generation of the derived features.

### Columns handled

- `City`
- `Zip Code`
- `Latitude`
- `Longitude`
- `Lat Long`, only as a defensive drop when present

### Rationale

The geographic signal exists, but `City` has high cardinality and many rare categories. Keeping all geographic handling in one dedicated transformer lets us:

- test competing strategies on the same pipeline skeleton;
- avoid different manual drops between the baseline and the experimental rounds;
- reduce leakage in supervised strategies;
- drop the raw geographic columns in the right place, without cluttering the `preprocessor`.

### Implemented strategies

#### `drop`

Drops every raw geographic column.

Use it for a baseline without geographic information that still starts from the same `X` as the notebook.

#### `frequency`

Replaces `City` with its observed frequency in training.

Strengths:
- simple;
- stable;
- unsupervised.

Limitation:
- measures prevalence, not churn risk.

#### `target`

Replaces `City` with a smoothed mean churn rate.

Main parameter:
- `target_smoothing`, default `20`

Strengths:
- keeps the supervised signal of the city;
- reduces instability for rare cities by shrinking towards the global mean.

#### `risk_band`

First computes a smoothed churn rate per city, then bins that score into `low_risk`, `mid_risk` and `high_risk`.

Strengths:
- keeps the idea of target-based encoding;
- easier to interpret;
- less sensitive to rare categories than a raw mean.

Note:
- this strategy does not implement IV/WoE;
- it is a supervised target-based binning with count-based shrinkage.

#### `zip_region`

Uses `Zip Code` to produce a categorical `Geo_Region` from the geographic centroid learned in `fit`.

How it works:
- in `fit`, the transformer learns each ZIP's centroid from `Latitude` and `Longitude`;
- it then maps that centroid to a macro region (`socal`, `central`, `norcal`);
- in `transform`, it only looks up the `Zip Code`;
- unseen or invalid ZIPs go to `other`.

Strengths:
- closer to the real geography of the dataset than a ZIP-range heuristic;
- still interpretable;
- does not depend on the target.

#### `geo_cluster`

Uses `Latitude` and `Longitude` to produce `Geo_Cluster`.

How it works:
- fits `KMeans` in `fit`;
- picks `k` automatically with the elbow method;
- turns the cluster into a category (`cluster_0`, `cluster_1`, etc.);
- uses `cluster_missing` for missing coordinates.

Strengths:
- captures spatial structure without depending on the city name;
- reduces geographic granularity in a data-driven way.

### Important operational rule

Whatever the strategy, `GeoTransformer` is responsible for dropping the raw geographic columns once the derived feature has been created. This guarantees the `ColumnTransformer` only receives the final representation, not the original columns.

## 3. Dedicated encoders in `features/encoders.py`

### Role

Hold small reusable implementations, leaving `GeoTransformer` as the strategy orchestrator.

### Available encoders

- `FrequencyEncoder`
- `TargetEncoder`
- `RiskBandEncoder`
- `ZipRegionEncoder`
- `GeoClusterEncoder`

### Rationale

Separating encoders from the transformer improves maintenance, testing and reuse:

- `GeoTransformer` decides the strategy;
- each encoder implements its specific statistical or geographic logic;
- future work can reuse these blocks without duplication.

## 4. Relationship with the notebook and with production

### Experimentation notebook

The notebook keeps the same overall structure. The only change is in the lines that create the `GeoTransformer`, switching strategies and parameters when needed.

### Production pipeline

These new geographic strategies belong only to the experimentation flow for now.

Why:
- `make_dataset.py` is unchanged;
- the current production pipeline still runs without `Zip Code`, `Latitude` and `Longitude`;
- the raw data in the notebook remains the right place to test `zip_region` and `geo_cluster`.

## 5. Future path: MLPEmbedding

The city embedding stays outside `GeoTransformer`.

Expected future flow:

1. index the city as integer IDs;
2. pass those IDs to an `nn.Embedding` layer;
3. concatenate the embedding with the other MLP features.

This decision stands because the embedding depends on the network's training loop and should not be confused with classic tabular encodings.

## Expected benefits

- Less coupling between the notebook and the transformation logic.
- More consistency between training, validation and experimental inference.
- Lower leakage risk in supervised strategies.
- Better comparability between the baseline, structural FE and the geographic rounds.
- A cleaner base for later work on experiment logging, feature selection and MLP-specific embeddings.
