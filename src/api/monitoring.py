"""Drift monitor singleton for the API."""

from __future__ import annotations

from src.api.metrics import DRIFT_METRICS
from src.models.production import (
    BASE_DIR,
    CONFIG_PATH,
    load_production_settings,
    load_yaml_config,
)
from src.monitoring.live import DriftMonitor

_monitor: DriftMonitor | None = None


def reset_drift_monitor() -> None:
    """Reload the reference profile on next use (a new model brings its own)."""
    global _monitor
    _monitor = None


def get_drift_monitor() -> DriftMonitor:
    """Load the reference profile once and reuse the monitor."""
    global _monitor
    if _monitor is None:
        settings = load_production_settings(config_path=CONFIG_PATH, workspace_root=BASE_DIR)
        drift_config = (load_yaml_config(CONFIG_PATH).get("monitoring") or {}).get("drift", {})
        _monitor = DriftMonitor.from_path(
            settings.reference_profile_path,
            drift_config,
            metrics=DRIFT_METRICS,
        )
    return _monitor
