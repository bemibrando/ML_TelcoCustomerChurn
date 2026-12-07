"""Tests for drift detection (src/monitoring)."""

import numpy as np
import pandas as pd
import pytest

from src.monitoring import run_drift_check as drift_cli
from src.monitoring.drift import (
    UNSEEN,
    DriftThresholds,
    build_reference_profile,
    compute_drift,
    load_profile,
    population_stability_index,
    report_to_markdown,
    save_profile,
)
from src.monitoring.live import DriftMonitor


def make_frame(n, *, mean=50.0, contract_shares=(0.6, 0.4), seed=0, contracts=("Monthly", "Yearly")):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "Monthly Charges": rng.normal(mean, 10, n),
            "Contract": rng.choice(list(contracts), size=n, p=list(contract_shares)),
        }
    )


@pytest.fixture
def profile():
    reference = make_frame(5000)
    probabilities = np.random.default_rng(1).beta(2, 5, len(reference))
    return build_reference_profile(reference, probabilities)


def test_psi_is_zero_for_identical_distributions():
    assert population_stability_index([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0.0)


def test_psi_grows_with_the_shift():
    small = population_stability_index([0.5, 0.5], [0.45, 0.55])
    large = population_stability_index([0.5, 0.5], [0.1, 0.9])
    assert 0 < small < 0.1 < 0.25 < large


def test_same_distribution_is_ok(profile):
    report = compute_drift(profile, make_frame(2000, seed=2))
    assert report["status"] == "ok"
    assert report["drifted_features"] == []
    assert report["max_feature_psi"] < 0.1


def test_numeric_shift_is_flagged(profile):
    report = compute_drift(profile, make_frame(2000, mean=62.0, seed=3))
    feature = report["features"]["Monthly Charges"]
    assert feature["status"] == "drift"
    assert feature["current_mean"] > feature["reference_mean"] + 10
    assert report["status"] == "drift"
    assert report["drifted_features"] == ["Monthly Charges"]


def test_categorical_shift_and_unseen_category(profile):
    batch = make_frame(
        2000,
        contracts=("Monthly", "Yearly", "Weekly"),
        contract_shares=(0.3, 0.6, 0.1),
        seed=4,
    )
    feature = compute_drift(profile, batch)["features"]["Contract"]
    assert feature["status"] == "drift"
    assert feature["unseen_share"] == pytest.approx(0.1, abs=0.02)
    assert feature["current_shares"][UNSEEN] == pytest.approx(0.1, abs=0.02)
    assert feature["p_value"] < 0.01


def test_prediction_drift_sets_dataset_drift(profile):
    probabilities = np.random.default_rng(5).beta(5, 2, 2000)
    report = compute_drift(profile, make_frame(2000, seed=5), probabilities)
    assert report["prediction"]["status"] == "drift"
    assert report["dataset_drift"] is True
    assert report["status"] == "drift"


def test_dataset_drift_needs_enough_drifted_features(profile):
    report = compute_drift(
        profile,
        make_frame(2000, mean=62.0, seed=6),
        thresholds=DriftThresholds(drift_share=0.6),
    )
    assert report["status"] == "drift"
    assert report["dataset_drift"] is False


def test_small_batches_report_insufficient_data(profile):
    report = compute_drift(profile, make_frame(20, mean=80.0, seed=7))
    assert report["status"] == "insufficient_data"
    assert report["dataset_drift"] is False


def test_missing_column_is_reported(profile):
    report = compute_drift(profile, make_frame(500, seed=8).drop(columns=["Contract"]))
    assert report["features"]["Contract"]["status"] == "missing"


def test_profile_round_trip_and_markdown(profile, tmp_path):
    path = save_profile(profile, tmp_path / "profile.json")
    loaded = load_profile(path)
    assert loaded["features"].keys() == profile["features"].keys()

    report = compute_drift(loaded, make_frame(2000, mean=62.0, seed=9))
    markdown = report_to_markdown(report)
    assert "| Monthly Charges | numeric |" in markdown
    assert "`drift`" in markdown


def test_thresholds_from_config_ignores_unknown_keys():
    thresholds = DriftThresholds.from_config({"psi_drift": 0.3, "window_size": 500})
    assert thresholds.psi_drift == 0.3
    assert thresholds.psi_warning == 0.1


class _FakeMetric:
    def __init__(self):
        self.values = {}
        self._label = None

    def labels(self, **labels):
        self._label = tuple(sorted(labels.items()))
        return self

    def set(self, value):
        self.values[self._label] = value
        self._label = None

    def inc(self, amount=1):
        self.values[self._label] = self.values.get(self._label, 0) + amount
        self._label = None


def _fake_metrics():
    names = ["feature_psi", "prediction_psi", "drift_share", "dataset_drift",
             "drift_status", "window_size", "checks_total"]
    return {name: _FakeMetric() for name in names}


def test_monitor_checks_every_n_records_and_publishes(profile):
    metrics = _fake_metrics()
    monitor = DriftMonitor(profile, window_size=500, check_every=200, metrics=metrics)

    batch = make_frame(150, mean=62.0, seed=10)
    monitor.observe(batch, np.full(150, 0.3))
    assert monitor.last_report is None  # not due yet

    monitor.observe(make_frame(150, mean=62.0, seed=11), np.full(150, 0.3))
    assert monitor.last_report is not None
    assert monitor.last_report["n_rows"] == 300
    assert metrics["drift_status"].values[None] == 2
    assert metrics["feature_psi"].values[(("feature", "Monthly Charges"),)] >= 0.25


def test_monitor_window_is_bounded(profile):
    monitor = DriftMonitor(profile, window_size=100, check_every=1000)
    monitor.observe(make_frame(250, seed=12), np.full(250, 0.3))
    assert monitor.window_count == 100


def test_monitor_without_profile_is_disabled(tmp_path):
    monitor = DriftMonitor.from_path(tmp_path / "missing.json")
    assert monitor.enabled is False
    monitor.observe(make_frame(10), np.zeros(10))  # no error
    assert monitor.check() is None


def test_cli_exit_code_follows_fail_on_drift(monkeypatch, tmp_path):
    markdown = tmp_path / "report.md"
    markdown.write_text("# report", encoding="utf-8")
    report = {"status": "drift", "report_paths": {"markdown": str(markdown)}}
    monkeypatch.setattr(drift_cli, "run_drift_check", lambda *args, **kwargs: report)

    assert drift_cli.main(["--input", "x.csv"]) == 0
    assert drift_cli.main(["--input", "x.csv", "--fail-on-drift"]) == 1
