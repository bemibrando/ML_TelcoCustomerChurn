"""Inject controlled drift into a batch of customers (for the Drift simulator page).

Two kinds of shift, chosen per feature:

- numeric: scale by a percentage and/or add a constant (results are clipped at 0);
- categorical: move a share of the customers who are *not* already in a target category into it.

After shifting, service fields are made consistent again (e.g. customers moved to
Internet Service = "No" get "No internet service" for the add-on services), so every shifted
record is still a valid API request.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portal.lib.schema import FIELD_BY_NAME, enforce_dependencies


@dataclass(frozen=True)
class NumericShift:
    feature: str
    scale_pct: float = 0.0  # +20 means ×1.20
    add: float = 0.0

    def describe(self) -> str:
        parts = []
        if self.scale_pct:
            parts.append(f"{self.scale_pct:+.0f}%")
        if self.add:
            parts.append(f"{self.add:+g}")
        return f"{self.feature}: {' and '.join(parts) or 'no change'}"


@dataclass(frozen=True)
class CategoricalShift:
    feature: str
    target: str
    share: float  # 0-1 share of the other customers moved to `target`

    def describe(self) -> str:
        return f"{self.feature}: {self.share:.0%} of the others moved to '{self.target}'"


Shift = NumericShift | CategoricalShift


def apply_shifts(
    df: pd.DataFrame,
    shifts: list[Shift],
    *,
    seed: int = 0,
    keep_total_consistent: bool = True,
) -> pd.DataFrame:
    """Return a shifted copy of `df` (the input is not modified)."""
    rng = np.random.default_rng(seed)
    shifted = df.copy()

    for shift in shifts:
        if shift.feature not in FIELD_BY_NAME:
            raise ValueError(f"Unknown feature: {shift.feature}")
        if isinstance(shift, NumericShift):
            values = pd.to_numeric(shifted[shift.feature], errors="coerce")
            new_values = (values * (1 + shift.scale_pct / 100) + shift.add).clip(lower=0)
            if shift.feature == "Tenure Months":
                new_values = new_values.round().astype(int)
            shifted[shift.feature] = new_values
        else:
            options = FIELD_BY_NAME[shift.feature].options
            if shift.target not in options:
                raise ValueError(f"{shift.feature}: '{shift.target}' is not one of {', '.join(options)}")
            candidates = shifted.index[shifted[shift.feature] != shift.target]
            n_moved = int(round(len(candidates) * min(max(shift.share, 0.0), 1.0)))
            if n_moved:
                moved = rng.choice(candidates, size=n_moved, replace=False)
                shifted.loc[moved, shift.feature] = shift.target

    if keep_total_consistent:
        changed = {s.feature for s in shifts if isinstance(s, NumericShift)}
        if changed & {"Monthly Charges", "Tenure Months"} and "Total Charges" not in changed:
            # Keep billed-to-date in line with the shifted tenure × monthly charges.
            ratio = _safe_ratio(df)
            shifted["Total Charges"] = (
                pd.to_numeric(shifted["Tenure Months"]) * pd.to_numeric(shifted["Monthly Charges"]) * ratio
            ).round(2)

    fixed = [enforce_dependencies(record) for record in shifted.to_dict(orient="records")]
    return pd.DataFrame(fixed, index=shifted.index)[df.columns]


def _safe_ratio(df: pd.DataFrame) -> pd.Series:
    """Per-customer Total / (tenure × monthly) in the original data, 1 where undefined."""
    expected = pd.to_numeric(df["Tenure Months"]) * pd.to_numeric(df["Monthly Charges"])
    ratio = pd.to_numeric(df["Total Charges"]) / expected.replace(0, np.nan)
    return ratio.fillna(1.0)


def share_table(before: pd.DataFrame, after: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Category shares (or numeric summary) before and after, for display."""
    if FIELD_BY_NAME[feature].kind == "number":
        return pd.DataFrame(
            {
                "before": pd.to_numeric(before[feature]).describe()[["mean", "25%", "50%", "75%"]],
                "after": pd.to_numeric(after[feature]).describe()[["mean", "25%", "50%", "75%"]],
            }
        ).round(2)
    return pd.DataFrame(
        {
            "before": before[feature].value_counts(normalize=True),
            "after": after[feature].value_counts(normalize=True),
        }
    ).fillna(0.0)
