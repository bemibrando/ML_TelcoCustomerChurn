# Plan — Separate `MLP` track with an embedding for `City`

## Summary

Build a separate experimental track for an `MLP` with a `City` embedding, without forcing it into the current tabular `Pipeline`. The idea is to reuse the existing `FeatureEngineerTransformer`, `preprocessor` and `MLP` training logic, but split the flow into two branches:

- tabular branch: every feature except raw geography and `City`
- categorical branch: `City` converted to integer indices and fed to `nn.Embedding`

This track is used only in the experimentation notebook, as a controlled comparison against the current tabular `MLP`.

## Implementation

### 1. New architecture in `src/models/mlp.py`

Add `CityEmbeddingMLP`.

Interface:
- `input_dim`
- `n_cities`
- `embedding_dim`
- `hidden_dim`
- `output_dim=1`

Forward:
1. takes `x_tabular` and `x_city`
2. applies `nn.Embedding` to `x_city`
3. concatenates the embedding with `x_tabular`
4. passes it through the dense backbone
5. returns a binary logit

### 2. New wrapper in `src/utils/exp.py`

Add `MLPEmbeddingClassifierWrapper`.

sklearn interface:
- `fit(X, y, sample_weight=None)`
- `predict_proba(X)`
- `predict(X)`
- `decision_function(X)`

Main parameters:
- `preprocessor`
- `feature_engineer`
- `city_column="City"`
- `geo_drop_columns=("Zip Code", "Latitude", "Longitude", "Lat Long")`
- `embedding_dim=None`
- `unknown_city_index=0`

### 3. Helpers in `src/utils/exp.py`

Add:
- `build_city_vocabulary`
- `encode_city_ids`
- `split_tabular_and_city`
- `make_embedding_dataloader`
- `infer_city_embedding_dim`

### 4. Training flow

In `fit`:
1. validate that `X` is a `DataFrame`
2. apply `feature_engineer`
3. split out `City`
4. drop raw geography from the tabular branch
5. fit the `preprocessor` on the training tabular branch only
6. build the vocabulary from training cities only
7. create two-input loaders
8. train with early stopping

In `predict_proba`:
1. apply `feature_engineer.transform`
2. split out `City`
3. transform the tabular part with `preprocessor_`
4. map cities to ids with `UNK=0`
5. run the forward pass and a sigmoid

### 5. Notebook `02_experimentation.ipynb`

No restructuring of the notebook.

In the `Embedding MLP with City` section, compare:
- `MLP_Tabular`
- `MLP_CityEmbedding`

Using:
- the same `cv`
- the same `scoring`
- the same table format
- the same structural FE block (`round3_fe_params`)

## Tests

### Unit tests

Cover:
- vocabulary construction with `UNK=0`
- encoding of an unseen city
- the split between the tabular branch and the `City` branch
- correct removal of geographic columns from the tabular branch
- forward output shape of `CityEmbeddingMLP`
- wrapper `fit/predict_proba` on a small dataset

### Functional tests

Check in the notebook that:
- the embedding MLP runs on the same split as the baseline
- the final table has the same format as the other rounds
- cities unseen in validation folds do not break the flow
- `City` is not duplicated in the tabular branch

## Assumptions

- the embedding track is experimental and separate from the tabular pipeline
- `City` still comes from the raw data in the notebook
- the current `preprocessor` is reused only in the tabular branch
- the new wrapper wraps FE + preprocessing + city indexing so each fold is evaluated fairly
