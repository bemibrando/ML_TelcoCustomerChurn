# MLflow Experiment Tracking Plan for `02_experimentation.ipynb`

## Summary

The first version of MLflow tracking is designed to be:

- **lean and easy to navigate**
- **faithful to the current notebook**
- **free of heavy refactoring**
- **safe for the `.ipynb`**
- **fully UTF-8 compatible**

It covers:

- the baseline
- feature-engineering Rounds 1 and 2
- Round 3, geographic encoding
- Round 4, feature selection
- tuning stage 1 with `RandomizedSearchCV` for `MLP` and `XGBoost`
- tuning stage 2 with `Optuna` for `MLP` and `XGBoost`

It also:

- logs split indices and synchronized metadata from the baseline onwards
- keeps helpers outside the notebook so the `.ipynb` stays light
- implements `Optuna`, which was missing before
- logs the **reduced parameter grid** as an artifact in both tuning stages
- stops `Optuna` on **timeout + convergence**
- treats **UTF-8 as a hard constraint**

## Hard constraint: UTF-8

This v1 has the following formal constraint:

- every new file is saved as **UTF-8**
- every change to [02_experimentation.ipynb](../notebooks/02_experimentation.ipynb) must **preserve UTF-8**
- new logic lives in helpers outside the notebook, to minimise rewrites of the `.ipynb`
- notebook text is changed only when strictly necessary
- the final check includes:
  - reading the notebook with `nbformat` without errors
  - a smoke check that the notebook still parses
  - an inspection for odd characters or visual corruption (see `tests/test_smoke.py`)

## Architecture and helpers

### Module `src/utils/mlflow_tracking.py`
Wraps the notebook's tracking.

Functions:
- `set_tracking(tracking_uri: str) -> None`
- `ensure_experiment(experiment_name: str) -> str`
- `start_experiment_run(experiment_name: str, run_name: str, nested: bool = False, tags: dict | None = None)`
- `log_params_safe(params: dict) -> None`
- `log_metrics_safe(metrics: dict[str, float | int]) -> None`
- `log_dataframe_artifact(df: pd.DataFrame, artifact_name: str) -> None`
- `log_json_artifact(payload: dict | list, artifact_name: str) -> None`
- `log_split_artifacts(train_val_idx, test_idx, metadata_train_val, metadata_test) -> None`
- `best_row_to_metrics(best_row: pd.Series | dict, prefix: str = "best") -> dict`

### Module `src/utils/optuna_search.py`
Moves all the `Optuna` logic out of the notebook.

Functions:
- `suggest_params_from_space(trial, search_space: dict) -> dict`
- `build_mlp_optuna_pipeline(preprocessor, fe_params: dict, params: dict) -> Pipeline`
- `build_xgb_optuna_pipeline(preprocessor, fe_params: dict, params: dict, y_reference) -> Pipeline`
- `evaluate_candidate_cv(estimator, X, y, cv, scoring) -> dict`
- `make_optuna_objective(model_name: str, pipeline_factory, X, y, cv, scoring, search_space: dict, trial_records: list)`
- `build_trials_df(trial_records: list[dict]) -> pd.DataFrame`
- `build_convergence_history(trials_df: pd.DataFrame, objective_col: str = "pr_auc_mean") -> pd.DataFrame`
- `should_stop_for_convergence(trials_df, patience_trials: int, min_improvement: float) -> bool`
- `run_optuna_study(...) -> tuple[study, trials_df, convergence_df, best_params, best_result]`

### Implementation principles
- the notebook remains the orchestrator
- existing computations stay where they are
- tracking is added as short cells at the end of each step
- no artificial artifacts beyond what is needed
- any table that is only displayed today and needs to go to MLflow is stored in a variable before logging

## Full experiment structure

### 1. Experiment `tc-f1-nb02-baselines`

**Parent run**
- `initial_baseline`

**Nested runs**
- `Dummy`
- `LogisticRegression`
- `DecisionTree`
- `RandomForest`
- `XGBoost`
- `MLP`

**Parent run `initial_baseline`**
- Params:
  - `phase=initial_baseline`
  - `cv_folds`
  - `primary_metric=pr_auc`
  - `random_state=42`
- Artifacts:
  - `results_cv.csv`
  - `mlp_wrapper_validation.csv`
  - `train_val_indices.csv`
  - `test_indices.csv`
  - `metadata_train_val.csv`
  - `metadata_test.csv`

**Nested runs**
- Params:
  - `model_name`
  - model hyperparameters
  - baseline FE flags
- Metrics:
  - `pr_auc_mean`
  - `pr_auc_std`
  - `roc_auc_mean`
  - `recall_mean`
  - `precision_mean`
  - `f1_mean`
  - `fit_time_mean_s`
  - `score_time_mean_s`

---

### 2. Experiment `tc-f1-nb02-feature-engineering`

**Parent runs**
- `round1_feature_engineering`
- `round2_feature_engineering`

**Nested runs**
- `LogisticRegression`
- `XGBoost`
- `MLP`

**Parent run**
- Params:
  - `phase=feature_engineering`
  - `round=1` or `round=2`
  - the round's FE flags
  - `uses_churn_score=False` in Round 1
  - `uses_churn_score=True` in Round 2
- Artifacts:
  - `results_cv_round1.csv`
  - `results_cv_round2.csv`

**Nested runs**
- Params:
  - `model_name`
  - FE flags used
- Metrics:
  - `pr_auc_mean`
  - `pr_auc_std`
  - `roc_auc_mean`
  - `recall_mean`
  - `precision_mean`
  - `f1_mean`
  - `fit_time_mean_s`
  - `score_time_mean_s`

---

### 3. Experiment `tc-f1-nb02-round3-city-encoding`

**Summary run**
- `round3_summary`

**Parent runs**
- `round3_logistic_regression`
- `round3_xgboost`
- `round3_mlp`

**Nested runs per strategy**
- LogisticRegression:
  - `frequency`
  - `target`
  - `geo_cluster`
  - `zip_region`
  - `risk_band`
- XGBoost:
  - `frequency`
  - `target`
  - `geo_cluster`
  - `zip_region`
  - `risk_band`
- MLP:
  - `frequency`
  - `target`
  - `geo_cluster`
  - `zip_region`
  - `risk_band`
  - `city_embedding`

**Run `round3_summary`**
- Artifacts:
  - `round3_results_all.csv`

**Model parent run**
- Params:
  - `phase=round3_city_encoding`
  - `model_name`
- Metrics:
  - `best_pr_auc_mean`
  - `best_roc_auc_mean`
  - `best_recall_mean`
- Artifacts:
  - `round3_results_<model>.csv`

**Strategy nested run**
- Params:
  - `model_name`
  - `strategy_name`
  - strategy-specific parameters when they exist
- Metrics:
  - `pr_auc_mean`
  - `roc_auc_mean`
  - `recall_mean`
  - `precision_mean`
  - `f1_mean`
  - `fit_time_mean_s`
  - `score_time_mean_s`

---

### 4. Experiment `tc-f1-nb02-feature-selection`

**Summary run**
- `selectkbest_summary`

**Runs**
- `selectkbest_logistic_regression`
- `selectkbest_xgboost`
- `selectkbest_mlp`
- `l1_based_logistic_regression`

**Run `selectkbest_summary`**
- Artifacts:
  - `results_fs.csv`
  - `round4_k_candidates.json`

**Runs `selectkbest_*`**
- Params:
  - `phase=feature_selection`
  - `method=selectkbest`
  - `model_name`
  - `k_grid`
  - `selectors_tested`
  - `sort_order=pr_auc>roc_auc>recall`
- Metrics:
  - `best_pr_auc_mean`
  - `best_pr_auc_std`
  - `best_roc_auc_mean`
  - `best_recall_mean`
  - `best_precision_mean`
  - `best_f1_mean`
  - `best_fit_time_mean_s`
  - `best_score_time_mean_s`
  - `best_k`
  - `best_selector`
- Artifacts:
  - `results_fs_<model>.csv`
  - `selector_summary_<model>.csv`
  - `k_summary_<model>.csv`
  - `k_best_<model>.csv`

**Run `l1_based_logistic_regression`**
- Params:
  - `phase=feature_selection`
  - `method=l1_based_selection`
  - `model_name=LogisticRegression`
  - `min_features_threshold=10`
  - `c_grid`
- Metrics:
  - `best_pr_auc_mean`
  - `best_roc_auc_mean`
  - `best_recall_mean`
  - `best_precision_mean`
  - `best_f1_mean`
  - `best_fit_time_mean_s`
  - `best_score_time_mean_s`
  - `best_c`
  - `best_n_selected_features`
- Artifacts:
  - `results_l1_logistic_regression.csv`
  - `l1_describe_logistic_regression.csv`

---

### 5. Experiment `tc-f1-nb02-tuning-stage1-randomsearch`

**Runs**
- `randomsearch_mlp`
- `randomsearch_xgboost`

**Run `randomsearch_mlp`**
- Params:
  - `phase=tuning_stage1`
  - `search_type=randomized_search`
  - `model_name=MLP`
  - `n_iter=100`
  - `cv_folds`
  - `refit_metric=pr_auc`
  - `random_state=42`
  - `uses_selectkbest=True`
  - `fixed_max_epochs=80`
  - `fixed_patience=16`
  - `fixed_threshold=0.5`
- Metrics:
  - `best_pr_auc_mean`
  - `best_pr_auc_std`
  - `best_roc_auc_mean`
  - `best_recall_mean`
  - `best_precision_mean`
  - `best_f1_mean`
  - `best_fit_time_mean_s`
  - `best_score_time_mean_s`
- Extra params of the best configuration:
  - `best_k`
  - `best_activation`
  - `best_hidden_dim`
  - `best_dropout`
  - `best_lr`
  - `best_weight_decay`
  - `best_batch_size`
- Artifacts:
  - `results_mlp_random_search.csv`
  - `best_mlp_result.json`
  - `best_mlp_params.json`
  - `best_mlp_selected_features.json`
  - `mlp_top20.csv`
  - `mlp_discrete_lift_summary.csv`
  - `mlp_numeric_ranges_summary.csv`
  - `mlp_param_effect_summary.csv`
  - `mlp_interactions_summary.csv`
  - `mlp_optuna_search_space.json`

**Run `randomsearch_xgboost`**
- Params:
  - `phase=tuning_stage1`
  - `search_type=randomized_search`
  - `model_name=XGBoost`
  - `n_iter=100`
  - `cv_folds`
  - `refit_metric=pr_auc`
  - `random_state=42`
  - `uses_selectkbest=False`
  - `feature_selection_mode=intrinsic`
- Metrics:
  - `best_pr_auc_mean`
  - `best_pr_auc_std`
  - `best_roc_auc_mean`
  - `best_recall_mean`
  - `best_precision_mean`
  - `best_f1_mean`
  - `best_fit_time_mean_s`
  - `best_score_time_mean_s`
- Extra params of the best configuration:
  - the run's best hyperparameters
- Artifacts:
  - `results_xgb_random_search.csv`
  - `best_xgb_result.json`
  - `best_xgb_params.json`
  - `xgb_top20.csv`
  - `xgb_discrete_lift_summary.csv`
  - `xgb_param_effect_summary.csv`
  - `xgb_optuna_search_space.json`

---

### 6. Experiment `tc-f1-nb02-tuning-stage2-optuna`

**Runs**
- `optuna_mlp`
- `optuna_xgboost`

**Strategy**
- no nested run per trial
- one run per study/model
- timeout + convergence
- full trials and convergence history logged as artifacts
- the reduced Optuna grid is also logged in this stage

**Stop rule**
- `timeout_seconds=3600`
- `convergence_patience_trials=50`
- `convergence_min_improvement=5e-3`

The study stops when:
- it reaches 1 hour; or
- 50 consecutive trials finish without improving the best `pr_auc_mean` by at least `0.005`

This mirrors, at trial level, the `min_delta` logic used by the MLP.

**Run `optuna_mlp`**
- Params:
  - `phase=tuning_stage2`
  - `search_type=optuna`
  - `model_name=MLP`
  - `study_direction=maximize`
  - `objective_metric=pr_auc`
  - `timeout_seconds=3600`
  - `convergence_patience_trials=50`
  - `convergence_min_improvement=5e-3`
  - `sampler_name=TPESampler`
  - `random_state=42`
- Metrics:
  - `best_pr_auc_mean`
  - `best_roc_auc_mean`
  - `best_recall_mean`
  - `best_precision_mean`
  - `best_f1_mean`
  - `best_fit_time_mean_s`
  - `best_score_time_mean_s`
  - `n_trials_completed`
  - `best_trial_number`
  - `total_runtime_s`
- Artifacts:
  - `optuna_trials_mlp.csv`
  - `optuna_top_trials_mlp.csv`
  - `optuna_convergence_history_mlp.csv`
  - `best_mlp_optuna_params.json`
  - `best_mlp_optuna_result.json`
  - `mlp_optuna_search_space.json`

**Run `optuna_xgboost`**
- same pattern as `MLP`
- Artifacts:
  - `optuna_trials_xgb.csv`
  - `optuna_top_trials_xgb.csv`
  - `optuna_convergence_history_xgb.csv`
  - `best_xgb_optuna_params.json`
  - `best_xgb_optuna_result.json`
  - `xgb_optuna_search_space.json`

## Optuna architecture in detail

### Code that stays in the notebook
Only these stay in the notebook:
- `mlp_optuna_search_space`
- `xgb_optuna_search_space`
- calls to the `Optuna` helper
- calls to the MLflow helper
- `display(...)` of the final results

All the search logic lives in `src/utils/optuna_search.py`.

### Optuna flow for the MLP
1. Read `mlp_optuna_search_space`
2. Build the pipeline with:
   - `FeatureEngineerTransformer(**round4_fe_params)`
   - `GeoTransformer(strategy="drop")`
   - `preprocessor`
   - `SelectKBest`
   - `StandardScaler(with_mean=False)`
   - `MLPClassifierWrapper`
3. In each trial:
   - suggest parameters
   - rebuild the pipeline
   - run `cross_validate`
   - compute mean metrics and standard deviations
   - store the result in `trial_records`
   - update the best value seen
   - check convergence with `5e-3`
   - return `pr_auc_mean`
4. At the end:
   - build `trials_df`
   - build `top_trials_df`
   - build `convergence_df`
   - get `best_params`
   - get `best_result`
   - log everything to MLflow

### Optuna flow for XGBoost
Same pattern, but without `SelectKBest` and `StandardScaler`. The pipeline uses:
- `FeatureEngineerTransformer(**round4_fe_params)`
- `GeoTransformer(strategy="drop")`
- `preprocessor`
- `XGBClassifier`

### Search-space convention
- lists:
  - `trial.suggest_categorical`
- continuous dict with `low/high/log`:
  - `trial.suggest_float`
- integer dict with `low/high/step`:
  - `trial.suggest_int`

### Sampler and pruning
- `optuna.samplers.TPESampler(seed=42)`
- no pruner in v1
- stop controlled by timeout + convergence

## Implementation checklist

### In the notebook
- add MLflow calls to every finished step
- store in variables the analytical tables that are only displayed today:
  - `mlp_discrete_lift_summary`
  - `mlp_numeric_ranges_summary`
  - `mlp_param_effect_summary`
  - `mlp_interactions_summary`
  - `xgb_discrete_lift_summary`
  - `xgb_param_effect_summary`
- save `results_cv` with round-specific names when logging
- save the L1 `describe()` as a dataframe
- fill in the empty `Optuna` cells

### Outside the notebook
- create `src/utils/mlflow_tracking.py`
- create `src/utils/optuna_search.py`

### In the Optuna stage
- implement `Optuna` for the `MLP`
- implement `Optuna` for `XGBoost`
- build the convergence history
- log the reduced grid in stage 2
- log the study runs to MLflow

## Tests and validation

### Tests
- `tests/test_mlflow_tracking.py`
  - dataframe logging
  - JSON logging
  - split indices + metadata logging
  - best-row extraction

- `tests/test_optuna_search.py`
  - search-space interpretation
  - `trials_df` generation
  - `convergence_df` generation
  - convergence stop at `5e-3`

### Smoke checks
- the notebook still parses
- the `Optuna` cells are no longer empty
- experiment, run and artifact names match the plan
- the notebook is still valid UTF-8
- reading via `nbformat` works
- no odd characters after editing

## Assumptions and defaults

- the notebook stays the main orchestrator
- v1 tracking does not serialize the final trained model
- serializing the refitted model after calibration, threshold and economic analysis is a later step (done in notebook 03)
- no extra charts or reports are generated just for MLflow
- `Round 3` is a separate experiment
- `Optuna` uses one run per study/model, no nested run per trial
- `Optuna` stops on `timeout + convergence`
- the convergence defaults are:
  - `50` trials of patience
  - `5e-3` minimum improvement
- **UTF-8 is a mandatory requirement for the notebook and the helpers**
