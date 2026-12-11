"""Model registry: register, promote, roll back (real MLflow on a temporary SQLite store)."""

import json
from dataclasses import replace

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.models import registry
from src.models.production import ProductionModelSettings, _apply_serving_metadata


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow writes artifacts under ./mlruns
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(registry, "registered_model_name", lambda config=None: "test-churn")
    production = tmp_path / "production"
    production.mkdir()
    return ProductionModelSettings(
        model_key="m", model_name="Test model", framework="sklearn", threshold=0.5,
        model_path=production / "model.pkl", metadata_path=production / "serving_metadata.json",
        required_columns=("x",), optional_columns=(), input_path=tmp_path / "in.csv",
        output_path=tmp_path / "out.csv", target_column=None,
        reference_profile_path=production / "reference_profile.json",
    )


def make_bundle(path, *, threshold, coef):
    path.mkdir()
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    model = LogisticRegression().fit(X * coef, [0, 0, 1, 1])
    joblib.dump(model, path / "model.pkl")
    (path / "serving_metadata.json").write_text(json.dumps({"threshold": threshold}), encoding="utf-8")
    (path / "reference_profile.json").write_text(json.dumps({"n_rows": 4, "tag": str(coef)}), encoding="utf-8")
    return path


def register(tmp_path, name, threshold, coef):
    return registry.register_bundle(
        make_bundle(tmp_path / name, threshold=threshold, coef=coef),
        threshold=threshold,
        metrics={"cv_pr_auc": 0.6 + coef / 10, "roi": 1.0},
        params={"hidden_dim": 8},
        source_config="config/x.yaml",
    )


def test_register_promote_and_rollback(store, tmp_path):
    assert register(tmp_path, "b1", 0.3, 1.0) == "1"
    assert register(tmp_path, "b2", 0.4, 2.0) == "2"

    state = registry.list_versions()
    assert state["champion"] is None and state["challenger"] == "2"
    assert [v["version"] for v in state["versions"]] == ["2", "1"]
    assert state["versions"][0]["aliases"] == ["challenger"]
    assert state["versions"][0]["threshold"] == 0.4
    assert state["versions"][0]["metrics"]["cv_pr_auc"] == pytest.approx(0.8)
    assert "sqlite (local file mlflow.db)" == state["tracking_uri"]

    registry.promote("1", store)
    served = _apply_serving_metadata(store)
    assert served.model_version == "1" and served.threshold == 0.3
    assert json.loads(store.reference_profile_path.read_text())["tag"] == "1.0"
    assert joblib.load(store.model_path).predict_proba(np.array([[3.0]]))[0, 1] > 0.5

    result = registry.promote("2", store)
    assert result == {"champion": "2", "previous": "1", "metadata": result["metadata"]}
    state = registry.list_versions()
    assert (state["champion"], state["previous"], state["challenger"]) == ("2", "1", None)
    assert _apply_serving_metadata(store).threshold == 0.4

    registry.rollback(store)
    state = registry.list_versions()
    assert (state["champion"], state["previous"]) == ("1", "2")
    served = _apply_serving_metadata(store)
    assert (served.model_version, served.threshold) == ("1", 0.3)
    assert state["versions"][1]["promoted_at"] is not None


def test_promoting_a_missing_version_changes_nothing(store, tmp_path):
    register(tmp_path, "b1", 0.3, 1.0)
    registry.promote("1", store)
    before = store.metadata_path.read_text()

    with pytest.raises(registry.RegistryError, match="no version 7"):
        registry.promote("7", store)

    assert registry.list_versions()["champion"] == "1"
    assert store.metadata_path.read_text() == before


def test_rollback_needs_a_previous_champion(store, tmp_path):
    register(tmp_path, "b1", 0.3, 1.0)
    registry.promote("1", store)
    with pytest.raises(registry.RegistryError, match="No previous champion"):
        registry.rollback(store)


def test_serving_metadata_overrides_config_threshold(tmp_path, store):
    store.metadata_path.write_text(json.dumps({"threshold": 0.27, "model_version": "5"}), encoding="utf-8")
    applied = _apply_serving_metadata(replace(store, threshold=0.9))
    assert (applied.threshold, applied.model_version) == (0.27, "5")


def test_version_metrics_from_experiment_config():
    config = {
        "optuna_result": {"best_metrics": {"pr_auc_mean": 0.68, "roc_auc_mean": 0.86}},
        "threshold_optimization": {"best_metrics": {"recall": 0.95, "precision": 0.41, "roi": 1.27}},
    }
    assert registry.version_metrics(config) == {
        "cv_pr_auc": 0.68, "cv_roc_auc": 0.86, "oof_recall": 0.95, "oof_precision": 0.41, "roi": 1.27,
    }
