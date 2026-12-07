"""Rolling-window drift monitor for the online API.

Keeps the latest scored records in memory, recomputes drift every ``check_every`` new
records, and publishes the result as Prometheus gauges. Monitoring must never break
predictions, so failures are logged and swallowed.
"""

from __future__ import annotations

import threading
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from src.monitoring.drift import (
    STATUS_DRIFT,
    STATUS_INSUFFICIENT,
    DriftThresholds,
    compute_drift,
    load_profile,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

_STATUS_CODES = {"ok": 0, "warning": 1, STATUS_DRIFT: 2, STATUS_INSUFFICIENT: -1}


class DriftMonitor:
    """Track recent inputs and probabilities and check them against a reference profile."""

    def __init__(
        self,
        profile: Mapping[str, Any] | None,
        *,
        thresholds: DriftThresholds | None = None,
        window_size: int = 1000,
        check_every: int = 100,
        metrics: Mapping[str, Any] | None = None,
    ):
        self.profile = profile
        self.thresholds = thresholds or DriftThresholds()
        self.window_size = window_size
        self.check_every = max(1, check_every)
        self._rows: deque[dict[str, Any]] = deque(maxlen=window_size)
        self._probabilities: deque[float] = deque(maxlen=window_size)
        self._since_last_check = 0
        self._lock = threading.Lock()
        self._metrics = metrics
        self.last_report: dict[str, Any] | None = None

    @classmethod
    def from_path(
        cls,
        profile_path: str | Path | None,
        config: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> "DriftMonitor":
        config = dict(config or {})
        profile = None
        if profile_path is not None and Path(profile_path).exists():
            profile = load_profile(profile_path)
        else:
            logger.warning(
                "Drift reference profile not found at %s; drift monitoring is disabled. "
                "Run `make train` to create it.",
                profile_path,
            )
        return cls(
            profile,
            thresholds=DriftThresholds.from_config(config),
            window_size=int(config.get("window_size", 1000)),
            check_every=int(config.get("check_every", 100)),
            metrics=metrics,
        )

    @property
    def enabled(self) -> bool:
        return self.profile is not None

    @property
    def window_count(self) -> int:
        return len(self._rows)

    def observe(self, frame: pd.DataFrame, probabilities: Sequence[float]) -> None:
        """Add scored records; recompute drift when enough new records have arrived."""
        if not self.enabled:
            return
        try:
            with self._lock:
                self._rows.extend(frame.to_dict(orient="records"))
                self._probabilities.extend(float(p) for p in probabilities)
                self._since_last_check += len(frame)
                due = self._since_last_check >= self.check_every
            if due:
                self.check()
        except Exception:  # noqa: BLE001 - monitoring must not break predictions
            logger.exception("Drift monitoring update failed")

    def check(self) -> dict[str, Any] | None:
        """Compute drift on the current window and publish the metrics."""
        if not self.enabled:
            return None
        with self._lock:
            frame = pd.DataFrame(list(self._rows))
            probabilities = list(self._probabilities)
            self._since_last_check = 0
        if frame.empty:
            return None

        report = compute_drift(self.profile, frame, probabilities, self.thresholds)
        self.last_report = report
        self._publish(report)
        if report["status"] == STATUS_DRIFT:
            logger.warning(
                "Data drift detected on %d records: %s",
                report["n_rows"],
                ", ".join(report["drifted_features"]) or "prediction distribution",
            )
        return report

    def _publish(self, report: Mapping[str, Any]) -> None:
        if not self._metrics:
            return
        metrics = self._metrics
        for feature, result in report["features"].items():
            if result.get("psi") is not None:
                metrics["feature_psi"].labels(feature=feature).set(result["psi"])
        if report.get("prediction"):
            metrics["prediction_psi"].set(report["prediction"]["psi"])
        metrics["drift_share"].set(report["drift_share"])
        metrics["dataset_drift"].set(1 if report["dataset_drift"] else 0)
        metrics["drift_status"].set(_STATUS_CODES.get(report["status"], -1))
        metrics["window_size"].set(report["n_rows"])
        metrics["checks_total"].labels(status=report["status"]).inc()
