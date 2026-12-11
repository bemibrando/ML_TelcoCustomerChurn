"""Tests for GET /model/info content (src/api/model_info.py)."""

import json
from pathlib import Path

import yaml

from src.api.model_info import build_model_info
from src.models.production import ProductionModelSettings


def make_settings(tmp_path: Path) -> ProductionModelSettings:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "serving_metadata.json").write_text(
        json.dumps({"source_experiment_config": "config/best.yaml"}), encoding="utf-8"
    )
    (model_dir / "reference_profile.json").write_text(
        json.dumps({"created_at": "2026-12-06T00:00:00+00:00", "n_rows": 10, "prediction": {"mean": 0.4}}),
        encoding="utf-8",
    )
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "best.yaml").write_text(yaml.safe_dump({
        "features": {"engineering": {"drop_churn_score": True, "add_tenure_log": True, "add_tenure_group": False}},
        "model": {"name": "mlp", "params": {"hidden_dim": 40, "lr": 0.0004, "threshold": 0.21}},
        "cv": {"n_splits": 5},
        "tuning": {"n_trials": 50},
        "evaluation": {"activation_cost": 50.0, "retention_rate": 0.1},
        "optuna_result": {"primary_metric": "pr_auc", "best_trial_number": 39,
                          "best_metrics": {"pr_auc_mean": 0.686, "pr_auc_std": 0.013}},
        "threshold_optimization": {"primary_metric": "roi", "best_threshold": 0.21,
                                   "best_metrics": {"roi": 1.27, "tp": 5.0, "threshold": 0.21}},
    }), encoding="utf-8")
    return ProductionModelSettings(
        model_key="mlp_optuna_prod", model_name="MLP Optuna", framework="sklearn", threshold=0.21,
        model_path=model_dir / "model.pkl", metadata_path=model_dir / "serving_metadata.json",
        required_columns=("Gender", "Contract"), optional_columns=("City",),
        input_path=tmp_path / "in.csv", output_path=tmp_path / "out.csv", target_column="Churn Value",
        reference_profile_path=model_dir / "reference_profile.json",
    )


def test_build_model_info_reads_pipeline_files(tmp_path):
    info = build_model_info(make_settings(tmp_path), workspace_root=tmp_path)

    assert info["model"] == "MLP Optuna" and info["threshold"] == 0.21
    assert info["inputs"]["required"] == ["Gender", "Contract"]
    assert "Churn Score" in info["inputs"]["excluded"]
    assert info["inputs"]["engineered_features"] == ["tenure_log"]
    assert info["hyperparameters"] == {"hidden_dim": 40, "lr": 0.0004}
    assert info["tuning"]["cv"] == {"pr_auc": {"mean": 0.686, "std": 0.013}}
    assert info["tuning"]["best_trial"] == 39 and info["tuning"]["n_trials"] == 50
    assert info["threshold_optimization"]["metrics"] == {"roi": 1.27, "tp": 5.0}
    assert info["threshold_optimization"]["activation_cost"] == 50.0
    assert info["drift_reference"] == {"created_at": "2026-12-06T00:00:00+00:00", "rows": 10, "mean_probability": 0.4}


def test_build_model_info_tolerates_missing_files(tmp_path):
    settings = make_settings(tmp_path)
    settings.metadata_path.unlink()
    settings.reference_profile_path.unlink()
    info = build_model_info(settings, workspace_root=tmp_path)
    assert info["hyperparameters"] == {}
    assert info["drift_reference"] is None
