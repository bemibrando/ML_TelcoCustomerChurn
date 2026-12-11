# Hyperparameter Tuning

## Goal

This step optimises the hyperparameters of the final models once the feature space is defined.

In the current flow, the methodological order is:

1. Define a comparable baseline
2. Add feature engineering
3. Validate the gain from `Churn Score`
4. Test geographic variables and drop them from the final pipeline
5. Apply feature selection
6. Tune hyperparameters on the winning configuration

So tuning works on an input space that is already stable:

- business features derived by `FeatureEngineerTransformer`
- `Churn Score` kept
- geography removed with `GeoTransformer(strategy="drop")`
- feature selection fixed at `SelectKBest(score_func=f_classif, k=18)` for `XGBoost`
- feature selection fixed at `SelectKBest(score_func=mutual_info_classif, k=47)` for the `MLP`

> Note: the leakage audit in the [roadmap](ROADMAP.md) flags `Churn Score` as a possible leak
> (it is the output of another model). Confirm it is available at prediction time before using
> it in production.

## Methodology

For `XGBoost` and the `MLP`, the search is an exhaustive grid with a controlled time budget.

Principles:

- main selection metric: `recall`
- secondary tie-breaker: `pr_auc`
- validation: `cross_validate` with the same CV protocol as the notebook
- maximum budget: `30 minutes`
- time-based stop: when the budget runs out, the search stops and keeps the best configuration found so far

Why this design:

- `recall` is the priority metric for the problem
- `XGBoost` has a large search space and a higher compute cost
- the `MLP` is also expensive because of iterative training with early stopping
- a plain `GridSearchCV` has no natural time budget
- a manual search can be stopped safely without losing the best result seen so far

## Pipeline structure

The pipeline evaluated when tuning `XGBoost` is:

1. `FeatureEngineerTransformer(**round4_fe_params)`
2. `GeoTransformer(strategy="drop")`
3. `preprocessor`
4. `SelectKBest(score_func=f_classif, k=18)`
5. `XGBClassifier(...)`

This keeps the structure consistent with the conclusions of the previous rounds:

- keep only the features approved in the experimental flow
- remove geography from the final pipeline
- reduce dimensionality before the model

The pipeline evaluated when tuning the `MLP` is:

1. `FeatureEngineerTransformer(**round4_fe_params)`
2. `GeoTransformer(strategy="drop")`
3. `preprocessor`
4. `SelectKBest(score_func=mutual_info_classif, k=47)`
5. `StandardScaler(with_mean=False)`
6. `MLPClassifierWrapper(...)`

This stays compatible with the network used in the previous rounds, but fixes the best input space found for the `MLP`.

## XGBoost hyperparameters

### `n_estimators`

Number of trees.

Effect:

- higher values increase model capacity
- they also increase compute cost
- they can overfit unless balanced by the learning rate and regularisation

### `max_depth`

Maximum depth of each tree.

Effect:

- deeper trees capture more complex interactions
- they increase the risk of overfitting
- they make the model more sensitive to noise

### `learning_rate`

Step size of boosting.

Effect:

- smaller values make learning more stable
- they usually need more trees
- larger values train faster but can hurt generalisation

### `min_child_weight`

Minimum amount of information needed to create new splits.

Effect:

- larger values make the tree more conservative
- they help avoid fragile splits
- useful for controlling overfitting

### `subsample`

Fraction of rows used per tree.

Effect:

- smaller values add randomness
- they can improve generalisation
- very small values can reduce stability

### `colsample_bytree`

Fraction of columns used per tree.

Effect:

- reduces correlation between trees
- can improve robustness
- also controls the complexity of the ensemble

### `gamma`

Minimum gain required to accept a split.

Effect:

- larger values make the model more conservative
- they cut low-value splits
- they help prune weak interactions

### `reg_alpha`

L1 regularisation of the leaf weights.

Effect:

- pushes towards sparser solutions
- can reduce complexity
- useful when the model is too sensitive to noise

### `reg_lambda`

L2 regularisation of the leaf weights.

Effect:

- stabilises the weights
- reduces variance
- usually helps control overfitting gently

## MLP hyperparameters

In this round the `MLP` search space was opened conservatively. The architecture still has:

- a single hidden layer
- a binary output with one logit
- the same defaults used earlier in the project

Defaults kept:

- `activation="relu"`
- `hidden_dim=64`
- `batch_size=64`
- `lr=1e-3`
- `weight_decay=1e-5`
- `max_epochs=80`
- `patience=8`
- `threshold=0.5`

Important:

- `CityEmbeddingMLP` is not part of this tuning
- `dropout` is not part of this round
- the architecture change aimed at compatibility, not at deeper networks

### `activation`

Activation function of the hidden layer.

Supported options:

- `relu`
- `leaky_relu`
- `elu`
- `gelu`
- `tanh`

Effect:

- controls the shape of the non-linearity
- affects gradient flow and training stability
- can change how sensitive the network is to scale and saturated regions

### `hidden_dim`

Number of neurons in the hidden layer.

Effect:

- larger values increase the network's capacity
- they can capture more complex relationships
- they also increase overfitting risk and compute cost

### `lr`

Optimiser learning rate.

Effect:

- high values train faster but can be unstable
- low values tend to be more stable but slower

### `batch_size`

Mini-batch size during training.

Effect:

- smaller batches add more noise to the gradient
- larger batches can stabilise updates and improve throughput
- they also change the time per epoch

### `weight_decay`

L2 regularisation applied by the optimiser.

Effect:

- reduces the effective complexity of the weights
- helps contain overfitting
- usually the main regulariser in small networks

### `patience`

Controls early stopping.

Effect:

- smaller values stop training earlier
- larger values allow more epochs before stopping
- directly affects the balance between compute cost and convergence

### `threshold`

Decision threshold that turns a probability into a class.

Effect:

- does not change how the network is trained
- changes the trade-off between `recall` and `precision`
- especially important when the main goal is to maximise `recall`

## About dropout

`dropout` was not included in this round.

Why:

- the current network is small and shallow
- there is no strong evidence of overfitting yet that would justify the extra complexity
- in this configuration, `weight_decay` already covers the most immediate regularisation need

In practice, `dropout` randomly switches off some neurons during training. This reduces co-adaptation between units and can improve generalisation, but it can also:

- slow training down
- make convergence harder
- hurt small models when overfitting is not the main problem

(Later Optuna rounds did open `dropout`; the current production model uses `dropout = 0.2`–`0.3`, see the [model card](model_card.md).)

## Final selection criterion

The best configuration is the one with:

1. the highest `recall_mean`
2. on a tie, the highest `pr_auc_mean`

This aligns the search with the goal of the problem: catch positive cases first, without losing sight of probabilistic quality.

## Expected output

At the end of the search, the routine logs:

- the hyperparameters tested
- mean CV metrics
- mean fit and score time
- the best configuration found so far
- the best estimator refitted on the full set

If the `30 minute` limit is reached before the grid is finished, the experiment still produces a valid result: the best model found within the budget.
