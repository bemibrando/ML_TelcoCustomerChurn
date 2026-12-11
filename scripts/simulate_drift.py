"""Simulate production batches with known shifts and run the drift detector on them.

The IBM dataset is a single snapshot, so there is no real "later" data to compare with.
This script takes the 30% holdout customers as a stand-in for production traffic and
applies controlled shifts. A healthy detector should stay quiet on the unchanged batch and
flag the shifted ones.

Usage:
    uv run python scripts/simulate_drift.py
    uv run python scripts/simulate_drift.py --api-url http://localhost:8000   # also feed the API
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experimentation.prep_data import prep_data
from src.models.production import (
    build_inference_dataframe,
    load_production_model,
    load_production_settings,
    load_yaml_config,
)
from src.monitoring.drift import DriftThresholds, compute_drift, load_profile, write_report

SEED = 7


def _resample(df: pd.DataFrame, weights: pd.Series, n: int, rng: np.random.Generator) -> pd.DataFrame:
    probabilities = (weights / weights.sum()).to_numpy()
    index = rng.choice(len(df), size=n, replace=True, p=probabilities)
    return df.iloc[index].reset_index(drop=True)


def build_scenarios(base: pd.DataFrame) -> dict[str, tuple[str, pd.DataFrame]]:
    rng = np.random.default_rng(SEED)
    n = len(base)
    scenarios: dict[str, tuple[str, pd.DataFrame]] = {}

    scenarios["no_shift"] = ("Holdout customers as they are", base.copy())

    weights = np.where(base["Tenure Months"] <= 12, 6.0, 1.0)
    scenarios["new_customers"] = (
        "Acquisition campaign: customers with <= 12 months are 6x more frequent",
        _resample(base, pd.Series(weights), n, rng),
    )

    priced = base.copy()
    priced["Monthly Charges"] = priced["Monthly Charges"] * 1.20
    priced["Total Charges"] = priced["Total Charges"] * 1.20
    scenarios["price_increase"] = ("All prices raised by 20%", priced)

    fiber = base.copy()
    dsl = fiber.index[fiber["Internet Service"] == "DSL"]
    moved = rng.choice(dsl, size=len(dsl) // 2, replace=False)
    fiber.loc[moved, "Internet Service"] = "Fiber optic"
    fiber.loc[moved, "Monthly Charges"] = fiber.loc[moved, "Monthly Charges"] + 20
    scenarios["fiber_migration"] = ("Half of DSL customers moved to fiber (+20/month)", fiber)

    weights = np.where(base["Contract"] == "Month-to-month", 8.0, 1.0)
    scenarios["contract_mix"] = (
        "Month-to-month contracts become ~85% of the base",
        _resample(base, pd.Series(weights), n, rng),
    )

    scenarios["tiny_batch"] = ("Only 50 customers (too few to judge)", base.sample(50, random_state=SEED))
    return scenarios


def _markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in frame.itertuples(index=False)
    ]
    return "\n".join([header, divider, *body])


def _post_to_api(api_url: str, frame: pd.DataFrame) -> dict:
    import httpx

    records = frame.to_dict(orient="records")
    with httpx.Client(base_url=api_url, timeout=60) as client:
        for start in range(0, len(records), 200):
            client.post("/predict", json={"records": records[start : start + 200]}).raise_for_status()
        return client.get("/monitoring/drift", params={"refresh": True}).json()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", default=str(ROOT / "reports" / "drift" / "simulation"))
    parser.add_argument("--api-url", help="Also send each batch to a running API.")
    args = parser.parse_args()

    settings = load_production_settings()
    drift_cfg = (load_yaml_config().get("monitoring") or {}).get("drift", {})
    thresholds = DriftThresholds.from_config(drift_cfg)
    profile = load_profile(settings.reference_profile_path)
    model = load_production_model(settings, prefer_local=True)

    experiment_cfg = yaml.safe_load(
        (ROOT / "config" / "best_mlp_threshold_params.yaml").read_text(encoding="utf-8")
    )
    holdout = prep_data(experiment_cfg)["X_test"].reset_index(drop=True)

    rows = []
    for name, (description, batch) in build_scenarios(holdout).items():
        frame = build_inference_dataframe(
            batch,
            required_columns=settings.required_columns,
            optional_columns=settings.optional_columns,
        )
        probabilities = model.predict_proba(frame)[:, 1]
        report = compute_drift(profile, frame, probabilities, thresholds)
        report["scenario"] = {"name": name, "description": description}
        write_report(report, args.output_dir, name=name, title=f"Simulated drift: {name}")

        prediction = report["prediction"] or {}
        rows.append(
            {
                "scenario": name,
                "rows": report["n_rows"],
                "status": report["status"],
                "dataset drift": report["dataset_drift"],
                "drifted features": ", ".join(report["drifted_features"]) or "-",
                "max feature PSI": round(report["max_feature_psi"], 3),
                "prediction PSI": round(prediction.get("psi", float("nan")), 3),
                "flagged @ threshold": f"{(probabilities >= settings.threshold).mean():.0%}",
            }
        )
        if args.api_url:
            rows[-1]["API status"] = "-"
        if args.api_url and name != "tiny_batch":
            api_report = _post_to_api(args.api_url, batch[list(settings.required_columns)])
            rows[-1]["API status"] = (api_report.get("report") or {}).get("status")

    summary = pd.DataFrame(rows)
    table = _markdown_table(summary)
    print(table)
    summary_path = Path(args.output_dir) / "SUMMARY.md"
    summary_path.write_text(
        "# Simulated drift scenarios\n\n"
        "Generated by `scripts/simulate_drift.py` from the 30% holdout customers.\n\n"
        + table
        + "\n",
        encoding="utf-8",
    )
    print(f"\nReports written to {args.output_dir}")


if __name__ == "__main__":
    main()
