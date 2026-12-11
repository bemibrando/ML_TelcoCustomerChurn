"""Decision helpers for the portal: risk bands, retention levers, campaign economics, metrics.

Metrics are computed with numpy/pandas so the portal image does not need scikit-learn.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from portal.lib.schema import NO_INTERNET, enforce_dependencies

RISK_BANDS = ("Low", "Medium", "High", "Very high")


def risk_band(probability: float, threshold: float) -> str:
    """Low below the decision threshold; above it, split at 0.5 and 0.75."""
    if probability < threshold:
        return "Low"
    if probability < 0.5:
        return "Medium"
    if probability < 0.75:
        return "High"
    return "Very high"


@dataclass(frozen=True)
class Lever:
    name: str
    description: str
    record: dict[str, Any]


def retention_levers(record: dict[str, Any]) -> list[Lever]:
    """What-if variants of a customer that a retention team could offer.

    Each variant changes one thing; the model scores them so the team can see which offer
    moves the predicted risk most. This is the model's response, not a causal estimate.
    """
    levers: list[Lever] = []

    def add(name: str, description: str, **changes: Any) -> None:
        variant = enforce_dependencies({**record, **changes})
        if variant != record:
            levers.append(Lever(name, description, variant))

    if record["Contract"] == "Month-to-month":
        add("One-year contract", "Move to a 12-month contract", Contract="One year")
        add("Two-year contract", "Move to a 24-month contract", Contract="Two year")
    elif record["Contract"] == "One year":
        add("Two-year contract", "Move to a 24-month contract", Contract="Two year")

    if record["Payment Method"] in ("Electronic check", "Mailed check"):
        add(
            "Automatic payment",
            "Switch to credit card (automatic)",
            **{"Payment Method": "Credit card (automatic)"},
        )

    if record["Internet Service"] != "No":
        if record["Tech Support"] != "Yes":
            add("Add tech support", "Include tech support", **{"Tech Support": "Yes"})
        if record["Online Security"] != "Yes":
            add("Add online security", "Include online security", **{"Online Security": "Yes"})
        if record["Tech Support"] != "Yes" and record["Online Security"] != "Yes":
            add(
                "Support bundle",
                "Tech support + online security",
                **{"Tech Support": "Yes", "Online Security": "Yes"},
            )

    discounted = round(float(record["Monthly Charges"]) * 0.9, 2)
    add("10% discount", f"Monthly charges {record['Monthly Charges']:.2f} → {discounted:.2f}",
        **{"Monthly Charges": discounted})

    return [lever for lever in levers if lever.record.get("Internet Service") != NO_INTERNET]


def campaign_value(
    probability: float,
    cltv: float | None,
    *,
    activation_cost: float,
    retention_rate: float,
) -> dict[str, float] | None:
    """Expected economics of contacting one customer (same logic as docs/KPI.md).

    value at risk = p × CLTV; expected recovered = value at risk × retention rate;
    net = expected recovered − contact cost.
    """
    if cltv is None or pd.isna(cltv):
        return None
    value_at_risk = probability * cltv
    recovered = value_at_risk * retention_rate
    return {
        "value_at_risk": value_at_risk,
        "expected_recovered": recovered,
        "net": recovered - activation_cost,
        "roi": (recovered - activation_cost) / activation_cost if activation_cost else float("nan"),
    }


def classification_summary(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    predicted = (np.asarray(proba) >= threshold).astype(int)
    tp = int(((predicted == 1) & (y_true == 1)).sum())
    fp = int(((predicted == 1) & (y_true == 0)).sum())
    fn = int(((predicted == 0) & (y_true == 1)).sum())
    tn = int(((predicted == 0) & (y_true == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": recall,
        "precision": precision,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else float("nan"),
        "accuracy": (tp + tn) / len(y_true) if len(y_true) else float("nan"),
        "contacted_share": predicted.mean() if len(predicted) else float("nan"),
    }


def roc_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    """ROC-AUC via the rank-sum (Mann-Whitney) formula, with ties averaged."""
    y_true = np.asarray(y_true).astype(int)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(proba).rank(method="average").to_numpy()
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y_true: np.ndarray, proba: np.ndarray) -> float:
    """PR-AUC as average precision (same definition as scikit-learn)."""
    y_true = np.asarray(y_true).astype(int)
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(proba), kind="mergesort")
    scores = np.asarray(proba)[order]
    hits = y_true[order]
    # Evaluate at distinct score thresholds.
    distinct = np.r_[np.where(np.diff(scores))[0], len(scores) - 1]
    tp = np.cumsum(hits)[distinct]
    fp = (distinct + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / y_true.sum()
    recall_steps = np.diff(np.r_[0.0, recall])
    return float(np.sum(recall_steps * precision))


def threshold_curve(y_true: np.ndarray, proba: np.ndarray, thresholds: np.ndarray | None = None) -> pd.DataFrame:
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        summary = classification_summary(y_true, proba, float(t))
        rows.append({"threshold": float(t), **{k: summary[k] for k in ("recall", "precision", "contacted_share")}})
    return pd.DataFrame(rows)
