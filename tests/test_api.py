"""FastAPI tests using TestClient."""
# ruff: noqa: E402
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.main import app
from src.api.schemas import PredictionResult

client = TestClient(app)

_SAMPLE_RECORD = {
    "gender": "Male",
    "Senior Citizen": "No",
    "partner": "Yes",
    "dependents": "No",
    "Tenure Months": 24,
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "Fiber optic",
    "Online Security": "No",
    "Online Backup": "No",
    "Device Protection": "No",
    "Tech Support": "No",
    "Streaming TV": "Yes",
    "Streaming Movies": "Yes",
    "contract": "Month-to-month",
    "Paperless Billing": "Yes",
    "Payment Method": "Electronic check",
    "Monthly Charges": 85.0,
    "Total Charges": 2040.0,
    "CLTV": 3500,
}


class _DummyPredictor:
    model_name = "MLP Optuna"

    def records_to_frame(self, records):
        import pandas as pd

        return pd.DataFrame([record.model_dump(by_alias=True) for record in records])

    model_path = "models/production/mlp_optuna"
    model_uri = "runs:/dummy/model"
    threshold = 0.35

    def predict_batch(self, records, threshold=None):
        effective_threshold = self.threshold if threshold is None else threshold
        return [
            PredictionResult(
                churn_probability=0.82,
                churn_label=int(0.82 >= effective_threshold),
            )
            for _ in records
        ]


class _DummyDriftMonitor:
    enabled = True
    window_count = 0
    last_report = None

    def __init__(self):
        self.observed = []

    def observe(self, frame, probabilities):
        self.observed.append((len(frame), list(probabilities)))
        self.window_count += len(frame)

    def check(self):
        self.last_report = {"status": "ok", "n_rows": self.window_count}
        return self.last_report


_MONITOR = _DummyDriftMonitor()


@pytest.fixture(autouse=True)
def stub_predictor(monkeypatch):
    global _MONITOR
    _MONITOR = _DummyDriftMonitor()
    monkeypatch.setattr("src.api.main.get_predictor", lambda: _DummyPredictor())
    monkeypatch.setattr("src.api.main.get_drift_monitor", lambda: _MONITOR)


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model"] == "MLP Optuna"
    assert data["model_path"] == "models/production/mlp_optuna"
    assert data["model_uri"] == "runs:/dummy/model"
    assert data["threshold"] == pytest.approx(0.35)


def test_predict_batch_single_record():
    response = client.post("/predict", json={"records": [_SAMPLE_RECORD]})
    assert response.status_code == 200
    data = response.json()
    assert data["model"] == "MLP Optuna"
    assert data["threshold"] == pytest.approx(0.35)
    assert data["n_records"] == 1
    assert len(data["predictions"]) == 1
    pred = data["predictions"][0]
    assert 0.0 <= pred["churn_probability"] <= 1.0
    assert pred["churn_label"] in (0, 1)


def test_predict_batch_multiple_records():
    response = client.post("/predict", json={"records": [_SAMPLE_RECORD] * 5})
    assert response.status_code == 200
    data = response.json()
    assert data["n_records"] == 5
    assert len(data["predictions"]) == 5


def test_predict_invalid_body_returns_422():
    response = client.post("/predict", json={"records": []})
    assert response.status_code == 422


def test_predict_missing_field_returns_422():
    incomplete_record = {
        key: value for key, value in _SAMPLE_RECORD.items() if key != "gender"
    }
    response = client.post("/predict", json={"records": [incomplete_record]})
    assert response.status_code == 422


def test_health_latency_header():
    response = client.get("/health")
    assert "x-latency-ms" in response.headers


def test_predict_accepts_record_without_cltv():
    record = {key: value for key, value in _SAMPLE_RECORD.items() if key != "CLTV"}
    response = client.post("/predict", json={"records": [record]})
    assert response.status_code == 200


def test_predict_feeds_the_drift_monitor():
    client.post("/predict", json={"records": [_SAMPLE_RECORD, _SAMPLE_RECORD]})
    assert _MONITOR.observed == [(2, [0.82, 0.82])]


def test_drift_endpoint_returns_latest_report():
    client.post("/predict", json={"records": [_SAMPLE_RECORD]})

    response = client.get("/monitoring/drift")
    assert response.status_code == 200
    assert response.json() == {"enabled": True, "window_records": 1, "report": None}

    refreshed = client.get("/monitoring/drift", params={"refresh": True}).json()
    assert refreshed["report"] == {"status": "ok", "n_rows": 1}


def test_drift_check_scores_the_batch_without_touching_the_window(monkeypatch):
    seen = {}

    def fake_compute_drift(profile, frame, probabilities, thresholds):
        seen.update(rows=len(frame), probabilities=list(probabilities))
        return {"status": "ok"}

    _MONITOR.profile = {"features": {}}
    _MONITOR.thresholds = None
    monkeypatch.setattr("src.api.main.compute_drift", fake_compute_drift)

    response = client.post("/monitoring/drift/check", json={"records": [_SAMPLE_RECORD] * 3})

    assert response.status_code == 200
    assert response.json()["report"] == {"status": "ok"}
    assert seen == {"rows": 3, "probabilities": [0.82, 0.82, 0.82]}
    assert _MONITOR.observed == []


def test_drift_check_when_monitoring_is_off():
    _MONITOR.enabled = False
    response = client.post("/monitoring/drift/check", json={"records": [_SAMPLE_RECORD]})
    assert response.json() == {"enabled": False, "window_records": 0, "report": None}


def test_predict_with_track_false_skips_drift_monitoring():
    response = client.post("/predict", params={"track": "false"}, json={"records": [_SAMPLE_RECORD]})
    assert response.status_code == 200
    assert _MONITOR.observed == []


def test_model_info_endpoint(monkeypatch):
    monkeypatch.setattr(_DummyPredictor, "settings", "settings", raising=False)
    monkeypatch.setattr("src.api.main.build_model_info", lambda settings: {"model": "MLP Optuna", "seen": settings})
    response = client.get("/model/info")
    assert response.status_code == 200
    assert response.json() == {"model": "MLP Optuna", "seen": "settings"}


# ---------------------------------------------------------------------------
# Model versions
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_registry(monkeypatch):
    calls = []
    monkeypatch.setattr("src.api.main.registry.list_versions",
                        lambda: {"registered_model": "m", "champion": "1", "versions": []})
    monkeypatch.setattr("src.api.main.registry.promote",
                        lambda version: calls.append(("promote", version)) or {"previous": "1"})

    def rollback():
        calls.append(("rollback",))
        return {"previous": "2"}

    monkeypatch.setattr("src.api.main.registry.rollback", rollback)
    monkeypatch.setattr("src.api.main.reset_predictor", lambda: calls.append(("reset",)))
    monkeypatch.setattr("src.api.main.reset_drift_monitor", lambda: None)
    return calls


def test_list_models_includes_served_version(fake_registry):
    response = client.get("/models")
    assert response.status_code == 200
    assert response.json()["champion"] == "1"
    assert "serving" in response.json()


def test_promote_reloads_the_model(fake_registry):
    response = client.post("/models/2/promote")
    assert response.status_code == 200
    assert response.json()["previous"] == "1"
    assert fake_registry == [("promote", "2"), ("reset",)]


def test_rollback_reloads_the_model(fake_registry):
    assert client.post("/models/rollback").json()["previous"] == "2"
    assert fake_registry == [("rollback",), ("reset",)]


def test_promote_maps_registry_errors(monkeypatch, fake_registry):
    from src.models.registry import RegistryError

    def missing(version):
        raise RegistryError("no version 9")

    monkeypatch.setattr("src.api.main.registry.promote", missing)
    response = client.post("/models/9/promote")
    assert response.status_code == 404
    assert response.json()["detail"] == "no version 9"


def test_version_changes_need_the_admin_token_when_set(monkeypatch, fake_registry):
    monkeypatch.setenv("API_ADMIN_TOKEN", "s3cret")
    assert client.post("/models/rollback").status_code == 401
    assert client.post("/model/reload", headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert client.post("/models/rollback", headers={"X-Admin-Token": "s3cret"}).status_code == 200


def test_predict_reports_the_model_version(monkeypatch):
    monkeypatch.setattr(_DummyPredictor, "model_version", "3", raising=False)
    response = client.post("/predict", json={"records": [_SAMPLE_RECORD]})
    assert response.json()["model_version"] == "3"
