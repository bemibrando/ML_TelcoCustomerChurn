# Proposed Experimentation Structure

## Purpose of this document

Consolidate how the project's experimentation step is organised, making explicit:

- the role of each model;
- which dataset versions are compared;
- when each technique enters the flow;
- why each methodological decision was made.

This document complements [experimentation.md](experimentation.md), but organises the execution around the project's central goal: develop the `MLP` into a final version that is technically sound and economically justified, using `Logistic Regression` as the mandatory baseline and the best tree model as the benchmark.

## Project assumptions

- The `MLP` is the main model of the project and the solution to develop further.
- `Logistic Regression` is the mandatory baseline.
- A single tree model is kept as the technical benchmark.
- The best tree model is chosen among `DecisionTree`, `RandomForest` and `XGBoost`.
- The main technical selection metric is `PR-AUC`.
- `CLTV` is not used as a main predictive feature in this base flow.
- `CLTV` is treated as business metadata for the economic evaluation and, in later steps, may be tested as `sample_weight`.

## Role of each model

### Logistic Regression

The mandatory baseline. It provides a simple, stable and interpretable reference to measure how much the `MLP` really adds.

### MLP

The target model. The whole experimental structure is designed to compare it fairly with the baseline and with a strong benchmark, while keeping the `MLP` as the main focus of development.

### Best tree model

The technical benchmark. It is not necessarily the model that goes to production, but it is an external yardstick to answer whether the `MLP` is competitive against a model family that is traditionally strong on tabular data.

## Overall experimentation strategy

Experimentation is organised in sequential blocks, to isolate the effect of each decision:

1. measure the initial predictive signal in the original dataset;
2. choose the tree benchmark;
3. compare the three main models under the same conditions;
4. introduce feature engineering in a controlled way;
5. test the effect of `Churn Score` separately;
6. apply feature selection with `SelectKBest`;
7. tune, mainly the `MLP`;
8. run the economic analysis with `CLTV`.

This order avoids mixing, in the same round, gains coming from the architecture, new features, the legacy score, feature selection and the economic criterion.

## Why not carry every model to the end

There is no point developing every model equally, because that is not the goal of the project. The project is not looking for any winning model to deploy. The goal is to make the technical case for the best possible `MLP`.

So:

- `Logistic Regression` stays because it is the mandatory baseline;
- the `MLP` stays because it is the focus of the project;
- only the best tree model stays, as the benchmark.

This cuts experimental cost without weakening the comparison.

## Common experimental protocol

These rules hold in every step:

- the same final holdout split;
- the same stratified cross-validation strategy;
- the same main metric (`PR-AUC`);
- the same logic for comparing folds;
- the same business assumptions throughout the analysis.

This way, the differences we observe can be attributed to the experiment itself, not to a change of protocol.

## Phases

### Phase 1 - Initial baseline on the original dataset

#### Goal

Check whether the original dataset has useful predictive signal and set the first comparison references.

#### Models evaluated

- `DummyClassifier`
- `LogisticRegression`
- `DecisionTree`
- `RandomForest`
- `XGBoost`
- `MLP`

#### What this phase answers

- is there predictive signal in the original dataset;
- is the `MLP` competitive from the start or not;
- which tree should continue as the benchmark;
- does the problem look more linear or non-linear.

#### Expected output

- an initial comparison table;
- the choice of the best tree model;
- three main tracks kept:
  - `LogisticRegression`
  - `MLP`
  - the best tree model

#### Why

We should not start developing the `MLP` without context. Before adding complexity, we need to know where the `MLP` starts relative to the baseline and to a strong benchmark.

### Phase 2 - Dataset with structural feature engineering

#### Goal

Add features derived from the EDA and measure the technical gain without mixing it with the legacy score of another model.

#### Includes

- structural derived features;
- transformations justified by the EDA;
- no `Churn Score` in this phase;
- no special geographic handling in this main phase.

#### Excludes

- `Churn Score`;
- the `GeoTransformer` geographic strategies.

#### What this phase answers

- do the EDA hypotheses really improve predictive power;
- does the feature-engineering gain show up consistently in the three main models;
- does the `MLP` make better use of the new features than the baseline.

#### Why

`Churn Score` amounts to stacking a previous model, so it distorts the reading of the impact of pure feature engineering. The geographic layer needs extra leakage control and regularisation, so it is handled in a separate or later step.

### Phase 3 - Dataset with feature engineering + Churn Score

#### Goal

Measure the effect of adding `Churn Score` as an extra source of information.

#### Models evaluated

- `LogisticRegression`
- `MLP`
- best tree

#### What this phase answers

- how much `Churn Score` raises performance compared with the previous phase;
- whether the `MLP` stays competitive once the problem includes stacking;
- whether the technical gain justifies the added complexity.

#### Why

`Churn Score` should not be treated as an ordinary feature. It changes the nature of the experiment, because it brings another model's output into the process. Its effect must therefore be measured separately.

### Phase 4 - Feature selection with SelectKBest

#### Goal

Find the most informative feature subsets, maximising `PR-AUC`.

#### Strategy

Apply `GridSearchCV` with `SelectKBest` using:

- `f_classif`
- `mutual_info_classif`

with the search driven by `PR-AUC`.

#### Models evaluated

- `LogisticRegression`
- `MLP`
- best tree

#### Important note

This step must run inside a `Pipeline`, so feature selection happens within each fold and leakage is avoided.

#### What this phase answers

- which value of `k` works best in each track;
- which selection criterion is more useful;
- whether reducing dimensionality helps the `MLP` technically and computationally.

#### Why

Running `SelectKBest` outside the pipeline would make the `MLP` implementation much more complex and open the door to methodological mistakes. Inside the `Pipeline`, the step is automated and correctly wrapped in cross-validation.

### Phase 5 - Special geographic handling

#### Goal

Evaluate the geographic signal separately with `GeoTransformer`, comparing supervised and unsupervised strategies without mixing this effect with the rest of feature engineering.

#### Important note

This phase is separate because the geographic strategies are methodologically sensitive. `target` and `risk_band` depend on the target; `zip_region` and `geo_cluster` depend on raw geographic columns that are not part of the current production flow.

#### Methodological requirement

The transformations must happen inside the `Pipeline`, so each fold's `fit` only learns from training data. This applies both to supervised encoders (`target`, `risk_band`) and to spatial strategies (`geo_cluster`).

#### Strategies evaluated

- `frequency`: uses the city's prevalence in training;
- `target`: uses the mean churn rate with smoothing;
- `risk_band`: uses a smoothed churn rate binned into `low/mid/high`;
- `zip_region`: produces `Geo_Region` from the geographic centroid learned for each ZIP;
- `geo_cluster`: produces `Geo_Cluster` from latitude and longitude with an automatic choice of `k`.

#### Why

The geographic signal exists, but `City` has high cardinality and many rare classes. Separating this layer avoids muddying the reading of the other FE improvements and lets us test more stable and interpretable representations.

### Phase 6 - Tuning

#### Goal

Find the best `MLP` configuration once the best technical version of the dataset and the best feature-selection strategy are defined.

#### Effort priority

- main tuning: `MLP`
- secondary, lighter tuning: `LogisticRegression` and the tree benchmark

#### What this phase answers

- which is the best technical `MLP` of the project;
- how much extra gain tuning brings over the base `MLP`.

#### Why

Since the `MLP` is the focus of the project, it should get most of the refinement effort. The other models only need enough tuning to keep the comparison honest.

### Phase 7 - Economic analysis with CLTV

#### Goal

Evaluate the models from a business point of view, using `CLTV` as economic metadata.

#### Minimum comparisons expected

- the finalist `LogisticRegression`;
- the tuned `MLP`;
- the finalist tree model.

#### How CLTV is used in this phase

- as economic evaluation metadata;
- to analyse the financial impact of prioritising customers;
- optionally, in a later experiment, as `sample_weight`.

#### Why

`CLTV` carries economic value and should not be mixed automatically into the model's feature set. It is first used to evaluate the economic quality of the prioritisation; later, in a dedicated round, it can be tested as a training weight.

## Why CLTV is not used directly as a feature in this flow

Three reasons:

1. the main goal is to evaluate the predictive model and the economic policy separately;
2. using `CLTV` as metadata makes the financial return easier to interpret without contaminating the predictive representation;
3. it gives a cleaner comparison between the gain from the model and the gain from the business strategy.

Keeping `CLTV` out of the feature set at first also stops the model from learning shortcuts that may not reflect the prioritisation goal.

## Why use a Pipeline

Even with the extra complexity of the `MLP`, a `Pipeline` is still the right choice for three reasons:

1. transformations such as feature engineering, encoding and feature selection are applied within each fold;
2. it reduces leakage risk;
3. it simplifies automating the search for `k` in `SelectKBest`.

For the `MLP`, this means building a wrapper compatible with the `scikit-learn` interface.

## Why turn feature engineering into a transformer

This improves experimental quality because it:

- encapsulates the feature-creation logic;
- guarantees consistent application inside cross-validation;
- reduces procedural code in the notebook;
- allows reuse in a `Pipeline` with `GridSearchCV`.

Besides organising the code better, it strengthens the methodological validity of the experiments.

## Why handle City separately

The geographic block is a special case: some strategies depend on the target, and others depend on raw geographic columns that do not go to production in the current flow. This creates a real leakage risk, and a risk of inconsistency between rounds if the handling is done manually outside the pipeline.

Therefore:

- geography should not be mixed with the other features in the first main FE block;
- its use should be a controlled experiment;
- the implementation should live in `GeoTransformer`.

## Why the economic analysis comes after the main technical definition

The economic analysis should not replace the technical baseline, but it should not stay invisible until the very end either. The proposed organisation keeps this logic:

- first stabilise the technical comparison;
- then measure economic value on the most relevant candidates.

This avoids spending effort on the financial analysis of models that are already technically uncompetitive, without leaving the business dimension as an afterthought.

## Experiment summary matrix

| Phase | Dataset / strategy | Models | Main goal |
| --- | --- | --- | --- |
| 1 | Original dataset | Dummy, LogReg, DT, RF, XGB, MLP | Choose the baseline, measure initial signal and pick the tree benchmark |
| 2 | Original dataset + structural FE | LogReg, MLP, best tree | Measure the pure FE gain |
| 3 | Structural FE + Churn Score | LogReg, MLP, best tree | Measure the stacking effect |
| 4 | Phase 2 and/or 3 + SelectKBest | LogReg, MLP, best tree | Find the best feature subset by PR-AUC |
| 5 | Separate geographic experiment | LogReg, MLP, best tree | Measure the impact of `frequency`, `target`, `risk_band`, `zip_region` and `geo_cluster` |
| 6 | Best technical configuration | MLP first | Tune the MLP |
| 7 | Evaluation with CLTV | LogReg, MLP, best tree | Compare economic performance |

## Recommended next steps

The suggested implementation order was:

1. turn the feature engineering into an sklearn-compatible transformer;
2. keep geography out of the general transformer;
3. build the `MLP` wrapper for use in a `Pipeline`;
4. assemble the pipeline with `FeatureEngineerTransformer`, `preprocessor`, `SelectKBest` and the estimator;
5. run phase 1 to choose the tree benchmark;
6. continue the remaining phases with only `LogReg`, `MLP` and the chosen benchmark.

(All six steps are implemented in `src/features/custom_transformers.py`, `src/utils/exp.py` and `notebooks/02_experimentation.ipynb`.)

## Conclusion

The proposed structure balances four needs of the project:

- methodological rigour;
- controlled implementation complexity;
- alignment with the central goal of delivering the best `MLP`;
- the ability to justify technical and economic decisions clearly.

The final design avoids leakage, reduces ambiguity, and keeps the focus on what the team actually needs to defend: whether a well-structured `MLP` really beats the baseline and stays competitive against a strong benchmark, while producing measurable economic value.
