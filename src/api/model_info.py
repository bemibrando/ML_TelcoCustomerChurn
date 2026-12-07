"""Model information for GET /model/info: what is served, how it was tuned and how it scores.

Everything comes from files written by the training pipeline, so the numbers always match the
served artifact:

- `serving_metadata.json` (make train): model name, threshold, input columns, source config;
- the source experiment config (`config/best_mlp_threshold_params.yaml`): hyperparameters,
  cross-validation metrics from the Optuna study, and the ROI threshold optimisation;
- `reference_profile.json`: when the drift reference was built and on how many rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from src.models.production import BASE_DIR, ProductionModelSettings

_PARAM_KEYS = (
    "hidden_dim",
    "activation",
    "dropout",
    "lr",
    "weight_decay",
    "batch_size",
    "max_epochs",
    "patience",
    "selector_k",
)
_CV_KEYS = ("pr_auc", "roc_auc", "recall", "precision", "f1_score")
_ECONOMIC_KEYS = (
    "roi",
    "iel",
    "vr",
    "vrec",
    "vp",
    "vd",
    "total_campaign_cost",
    "tp",
    "fp",
    "fn",
    "tn",
    "recall",
    "precision",
    "pr_auc",
    "roc_auc",
)


def _read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_model_info(
    settings: ProductionModelSettings,
    *,
    workspace_root: Path = BASE_DIR,
) -> dict[str, Any]:
    metadata = _read_json(settings.metadata_path)
    source = metadata.get("source_experiment_config")
    experiment = _read_yaml(workspace_root / source) if source else {}

    model_cfg: Mapping[str, Any] = experiment.get("model", {})
    params = model_cfg.get("params", {})
    tuning = experiment.get("optuna_result", {})
    cv_metrics = tuning.get("best_metrics", {})
    threshold_opt = experiment.get("threshold_optimization", {})
    economics = threshold_opt.get("best_metrics", {})
    evaluation = experiment.get("evaluation", {})
    engineering = experiment.get("features", {}).get("engineering", {})
    profile = _read_json(settings.reference_profile_path)

    return {
        "model": settings.model_name,
        "model_key": settings.model_key,
        "algorithm": model_cfg.get("name"),
        "threshold": settings.threshold,
        "source_config": source,
        "inputs": {
            "required": list(settings.required_columns),
            "optional": list(settings.optional_columns),
            "excluded": ["Churn Score", "Churn Reason", "Churn Label", "CLTV"]
            if engineering.get("drop_churn_score")
            else ["Churn Reason", "Churn Label", "CLTV"],
            "engineered_features": sorted(
                key.removeprefix("add_") for key, value in engineering.items() if key.startswith("add_") and value
            ),
        },
        "hyperparameters": {key: params[key] for key in _PARAM_KEYS if key in params},
        "tuning": {
            "primary_metric": tuning.get("primary_metric"),
            "best_trial": tuning.get("best_trial_number"),
            "n_trials": experiment.get("tuning", {}).get("n_trials"),
            "cv_folds": experiment.get("cv", {}).get("n_splits"),
            "cv": {
                key: {
                    "mean": _float_or_none(cv_metrics.get(f"{key}_mean")),
                    "std": _float_or_none(cv_metrics.get(f"{key}_std")),
                }
                for key in _CV_KEYS
                if f"{key}_mean" in cv_metrics
            },
        },
        "threshold_optimization": {
            "criterion": threshold_opt.get("primary_metric"),
            "best_threshold": _float_or_none(threshold_opt.get("best_threshold")),
            "activation_cost": _float_or_none(evaluation.get("activation_cost")),
            "retention_rate": _float_or_none(evaluation.get("retention_rate")),
            "metrics": {key: _float_or_none(economics[key]) for key in _ECONOMIC_KEYS if key in economics},
        },
        "drift_reference": {
            "created_at": profile.get("created_at"),
            "rows": profile.get("n_rows"),
            "mean_probability": (profile.get("prediction") or {}).get("mean"),
        }
        if profile
        else None,
    }
