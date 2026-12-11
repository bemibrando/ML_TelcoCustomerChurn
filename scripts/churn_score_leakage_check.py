"""Compare the tuned MLP with and without Churn Score (leakage check).

Runs 5-fold CV on the training split and a holdout evaluation for:
- the current config (Churn Score as input),
- the same model served without Churn Score (what the API does: the transformer fills 0),
- a retrain with drop_churn_score: true.

Usage: uv run python scripts/churn_score_leakage_check.py
"""
# ruff: noqa: E402
import copy
import json
import os
import sys
from pathlib import Path

import yaml
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from src.experimentation.build_pipeline import build_pipeline
from src.experimentation.prep_data import prep_data
from src.experimentation.run_experiment import build_cv

base = yaml.safe_load((ROOT / "config/best_mlp_params.yaml").read_text(encoding="utf-8"))
data = prep_data(base)
Xtr, ytr, Xte, yte = data["X_train"], data["y_train"], data["X_test"], data["y_test"]
print("train cols include Churn Score:", "Churn Score" in Xtr.columns, Xtr.shape, Xte.shape)

def holdout(pipe, X, y):
    p = pipe.predict_proba(X)[:, 1]
    out = {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p)}
    for t in (0.35, 0.5):
        out[f"recall@{t}"] = recall_score(y, p >= t)
        out[f"precision@{t}"] = precision_score(y, p >= t, zero_division=0)
    return out

results = {}
for drop in (False, True):
    cfg = copy.deepcopy(base)
    cfg["features"]["engineering"]["drop_churn_score"] = drop
    name = "without_churn_score" if drop else "with_churn_score"
    pipe = build_pipeline(cfg)
    cv = cross_validate(clone(pipe), Xtr, ytr, cv=build_cv(cfg), scoring=cfg["cv"]["scoring"], n_jobs=1)
    r = {f"cv_{m}": f"{cv['test_'+m].mean():.4f} ± {cv['test_'+m].std():.4f}" for m in cfg["cv"]["scoring"]}
    pipe.fit(Xtr, ytr)
    r.update({f"test_{k}": round(v, 4) for k, v in holdout(pipe, Xte, yte).items()})
    results[name] = r
    if not drop:
        Xz = Xte.drop(columns=["Churn Score"])  # what the API sends: transformer fills 0
        results["with_churn_score_served_without_it"] = {f"test_{k}": round(v, 4) for k, v in holdout(pipe, Xz, yte).items()}
        pz = pipe.predict_proba(Xz)[:, 1]
        results["with_churn_score_served_without_it"]["share_predicted_churn@0.35"] = round(float((pz >= 0.35).mean()), 4)
print(json.dumps(results, indent=2))
