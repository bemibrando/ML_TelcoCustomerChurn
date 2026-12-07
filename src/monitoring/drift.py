"""Data and prediction drift detection against a training reference profile.

The reference profile is a small JSON summary of the training inputs (and of the model's
probabilities on them), saved next to the production model at training time. A batch of
production inputs is compared against it with:

- PSI (population stability index) for every feature and for the predicted probabilities.
  Numeric columns are binned on the reference deciles; categorical columns use their categories
  plus an "unseen" bucket. PSI < 0.1 is stable, 0.1-0.25 is a moderate shift, >= 0.25 is drift.
- A chi-square goodness-of-fit test for categorical columns, reported as supporting evidence.
  With large batches it flags tiny shifts, so the status is driven by PSI.

Status of a check:

- ``drift``: at least one feature, or the prediction distribution, has PSI >= ``psi_drift``.
- ``warning``: nothing drifts, but something is in the moderate band (PSI >= ``psi_warning``).
- ``ok``: everything is stable.
- ``insufficient_data``: fewer than ``min_samples`` rows; statistics are reported but too noisy.

``dataset_drift`` is the stronger signal used to consider retraining: the share of drifted
features reaches ``drift_share``, or the prediction distribution itself drifts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats

PROFILE_VERSION = 1
UNSEEN = "__unseen__"
_EPS = 1e-4

STATUS_OK = "ok"
STATUS_WARNING = "warning"
STATUS_DRIFT = "drift"
STATUS_INSUFFICIENT = "insufficient_data"


@dataclass(frozen=True)
class DriftThresholds:
    """Decision thresholds for drift checks."""

    psi_warning: float = 0.1
    psi_drift: float = 0.25
    p_value: float = 0.01
    drift_share: float = 0.3
    min_samples: int = 100

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> "DriftThresholds":
        config = config or {}
        known = {field: config[field] for field in cls.__dataclass_fields__ if field in config}
        return cls(**known)


# ---------------------------------------------------------------------------
# Reference profile
# ---------------------------------------------------------------------------


def _numeric_edges(values: np.ndarray, n_bins: int) -> list[float]:
    """Inner bin edges at the reference quantiles (duplicates removed)."""
    quantiles = np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])
    return [float(edge) for edge in np.unique(quantiles)]


def _numeric_proportions(values: np.ndarray, edges: list[float]) -> np.ndarray:
    """Share of values in each bin: (-inf, e1], (e1, e2], ..., (ek, +inf)."""
    if len(values) == 0:
        return np.zeros(len(edges) + 1)
    indices = np.searchsorted(np.asarray(edges), values, side="left")
    counts = np.bincount(indices, minlength=len(edges) + 1)
    return counts / counts.sum()


def _numeric_summary(values: np.ndarray, n_bins: int) -> dict[str, Any]:
    edges = _numeric_edges(values, n_bins)
    return {
        "type": "numeric",
        "edges": edges,
        "proportions": _numeric_proportions(values, edges).tolist(),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def build_reference_profile(
    X: pd.DataFrame,
    probabilities: Iterable[float] | None = None,
    *,
    columns: Iterable[str] | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Summarise the training inputs (and probabilities) for later drift checks."""
    selected = list(columns) if columns is not None else list(X.columns)
    features: dict[str, Any] = {}

    for column in selected:
        series = X[column].dropna()
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            features[column] = _numeric_summary(series.to_numpy(dtype=float), n_bins)
        else:
            shares = series.astype(str).value_counts(normalize=True).sort_index()
            features[column] = {
                "type": "categorical",
                "categories": shares.index.tolist(),
                "proportions": shares.to_numpy(dtype=float).tolist(),
            }

    profile: dict[str, Any] = {
        "version": PROFILE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": int(len(X)),
        "n_bins": n_bins,
        "features": features,
        "prediction": None,
    }
    if probabilities is not None:
        profile["prediction"] = _numeric_summary(
            np.asarray(list(probabilities), dtype=float), n_bins
        )
    return profile


def save_profile(profile: Mapping[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return path


def load_profile(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Drift statistics
# ---------------------------------------------------------------------------


def population_stability_index(expected: Iterable[float], actual: Iterable[float]) -> float:
    """PSI between two distributions given as bin proportions."""
    expected_arr = np.clip(np.asarray(list(expected), dtype=float), _EPS, None)
    actual_arr = np.clip(np.asarray(list(actual), dtype=float), _EPS, None)
    expected_arr = expected_arr / expected_arr.sum()
    actual_arr = actual_arr / actual_arr.sum()
    return float(np.sum((actual_arr - expected_arr) * np.log(actual_arr / expected_arr)))


def _status_for_psi(psi: float, thresholds: DriftThresholds) -> str:
    if psi >= thresholds.psi_drift:
        return STATUS_DRIFT
    if psi >= thresholds.psi_warning:
        return STATUS_WARNING
    return STATUS_OK


def _numeric_drift(reference: Mapping[str, Any], values: np.ndarray) -> dict[str, Any]:
    actual = _numeric_proportions(values, reference["edges"])
    return {
        "type": "numeric",
        "psi": population_stability_index(reference["proportions"], actual),
        "reference_mean": reference["mean"],
        "current_mean": float(np.mean(values)) if len(values) else None,
    }


def _categorical_drift(reference: Mapping[str, Any], values: pd.Series) -> dict[str, Any]:
    categories = list(reference["categories"])
    expected = np.asarray(reference["proportions"], dtype=float)

    observed = values.astype(str)
    counts = observed.value_counts()
    known_counts = np.array([counts.get(category, 0) for category in categories], dtype=float)
    unseen_count = float(counts.drop(labels=categories, errors="ignore").sum())
    total = known_counts.sum() + unseen_count

    actual = np.append(known_counts, unseen_count) / total if total else np.zeros(len(categories) + 1)
    expected_with_unseen = np.append(expected, 0.0)
    psi = population_stability_index(expected_with_unseen, actual)

    smoothed = np.clip(expected_with_unseen, _EPS, None)
    smoothed = smoothed / smoothed.sum()
    if total:
        p_value = float(
            stats.chisquare(
                f_obs=np.append(known_counts, unseen_count),
                f_exp=smoothed * total,
            ).pvalue
        )
    else:
        p_value = None

    return {
        "type": "categorical",
        "psi": psi,
        "p_value": p_value,
        "unseen_share": float(unseen_count / total) if total else 0.0,
        "reference_shares": dict(zip(categories, expected.round(4).tolist())),
        "current_shares": dict(
            zip(categories + [UNSEEN], np.round(actual, 4).tolist())
        ),
    }


def compute_drift(
    profile: Mapping[str, Any],
    X: pd.DataFrame,
    probabilities: Iterable[float] | None = None,
    thresholds: DriftThresholds | None = None,
) -> dict[str, Any]:
    """Compare a batch of inputs (and probabilities) with the reference profile."""
    thresholds = thresholds or DriftThresholds()
    n_rows = int(len(X))
    features: dict[str, Any] = {}

    for column, reference in profile["features"].items():
        if column not in X.columns:
            features[column] = {"type": reference["type"], "psi": None, "status": "missing"}
            continue
        series = X[column].dropna()
        if reference["type"] == "numeric":
            result = _numeric_drift(reference, pd.to_numeric(series, errors="coerce").dropna().to_numpy())
        else:
            result = _categorical_drift(reference, series)
        result["status"] = _status_for_psi(result["psi"], thresholds)
        features[column] = result

    prediction = None
    if probabilities is not None and profile.get("prediction"):
        values = np.asarray(list(probabilities), dtype=float)
        prediction = _numeric_drift(profile["prediction"], values)
        prediction["status"] = _status_for_psi(prediction["psi"], thresholds)

    scored = [result for result in features.values() if result.get("psi") is not None]
    drifted = [name for name, result in features.items() if result.get("status") == STATUS_DRIFT]
    drift_share = len(drifted) / len(scored) if scored else 0.0
    dataset_drift = drift_share >= thresholds.drift_share or (
        prediction is not None and prediction["status"] == STATUS_DRIFT
    )

    prediction_status = prediction["status"] if prediction is not None else STATUS_OK
    if n_rows < thresholds.min_samples:
        status = STATUS_INSUFFICIENT
    elif drifted or prediction_status == STATUS_DRIFT:
        status = STATUS_DRIFT
    elif prediction_status == STATUS_WARNING or any(
        r.get("status") == STATUS_WARNING for r in features.values()
    ):
        status = STATUS_WARNING
    else:
        status = STATUS_OK

    return {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": n_rows,
        "reference_rows": profile.get("n_rows"),
        "status": status,
        "dataset_drift": bool(dataset_drift) and status != STATUS_INSUFFICIENT,
        "drift_share": drift_share,
        "drifted_features": drifted,
        "max_feature_psi": max((r["psi"] for r in scored), default=0.0),
        "features": features,
        "prediction": prediction,
        "thresholds": asdict(thresholds),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def report_to_markdown(report: Mapping[str, Any], title: str = "Drift report") -> str:
    """Render a drift report as a Markdown summary."""
    lines = [
        f"# {title}",
        "",
        f"- **Checked at:** {report['checked_at']}",
        f"- **Rows checked:** {report['n_rows']:,} (reference: {report.get('reference_rows') or 0:,})",
        f"- **Status:** `{report['status']}`",
        f"- **Drifted features:** {len(report['drifted_features'])} "
        f"({report['drift_share']:.0%}): {', '.join(report['drifted_features']) or 'none'}",
    ]
    prediction = report.get("prediction")
    if prediction:
        lines.append(
            f"- **Prediction PSI:** {prediction['psi']:.3f} (`{prediction['status']}`), "
            f"mean probability {prediction['reference_mean']:.3f} → {prediction['current_mean']:.3f}"
        )
    lines += [
        "",
        "| Feature | Type | PSI | Status | Detail |",
        "|---|---|---:|---|---|",
    ]
    ordered = sorted(
        report["features"].items(),
        key=lambda item: -(item[1].get("psi") or 0.0),
    )
    for name, result in ordered:
        psi = result.get("psi")
        if result["type"] == "numeric" and psi is not None:
            detail = f"mean {result['reference_mean']:.2f} → {result['current_mean']:.2f}"
        elif result["type"] == "categorical" and psi is not None:
            detail = f"p={result['p_value']:.3g}" if result["p_value"] is not None else ""
            if result["unseen_share"]:
                detail += f", unseen {result['unseen_share']:.1%}"
        else:
            detail = "column missing"
        psi_text = f"{psi:.3f}" if psi is not None else "—"
        lines.append(f"| {name} | {result['type']} | {psi_text} | {result['status']} | {detail} |")

    thresholds = report["thresholds"]
    lines += [
        "",
        f"PSI thresholds: warning ≥ {thresholds['psi_warning']}, drift ≥ {thresholds['psi_drift']}. "
        f"Dataset drift (retraining signal): `{report['dataset_drift']}`; raised when "
        f"≥ {thresholds['drift_share']:.0%} of features drift or the prediction distribution "
        "drifts.",
        "",
    ]
    return "\n".join(lines)


def write_report(
    report: Mapping[str, Any],
    output_dir: str | Path,
    name: str = "drift_report",
    title: str = "Drift report",
) -> tuple[Path, Path]:
    """Write the report as JSON and Markdown; return both paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{name}.json"
    md_path = output_dir / f"{name}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(report_to_markdown(report, title=title), encoding="utf-8")
    return json_path, md_path
