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


@pytest.fixture(autouse=True)
def stub_predictor(monkeypatch):
    monkeypatch.setattr("src.api.main.get_predictor", lambda: _DummyPredictor())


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
