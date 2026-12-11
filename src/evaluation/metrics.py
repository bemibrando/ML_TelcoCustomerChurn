"""Utility functions to compute model evaluation metrics."""

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def compute_metrics(y_true, y_proba, threshold: float = 0.5) -> dict:
    """
    Compute recall, precision, f1 and auc from predicted probabilities.

    Parameters
    ----------
    y_true : array-like — true labels
    y_proba : array-like — predicted probabilities for the positive class
    threshold : float — classification threshold (default 0.5)

    Returns
    -------
    dict with recall, precision, f1 and auc
    """
    y_true = np.array(y_true).ravel()
    y_pred = (np.array(y_proba) >= threshold).astype(int)

    return {
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_proba),
    }


def avg_metrics(metrics_list: list) -> dict:
    """
    Average a list of metric dictionaries (e.g. CV results).

    Parameters
    ----------
    metrics_list : list[dict] — list of dictionaries returned by compute_metrics

    Returns
    -------
    dict with the mean of each metric
    """
    return {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0]}
