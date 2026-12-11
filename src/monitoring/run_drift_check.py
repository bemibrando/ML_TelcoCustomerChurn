"""Batch drift check: compare a file of customers with the training reference profile.

Usage:
    python -m src.monitoring.run_drift_check --input data/new_batch.csv
    python -m src.monitoring.run_drift_check --input data/new_batch.csv --fail-on-drift

Writes ``<name>.json`` and ``<name>.md`` to the report directory (``monitoring.drift.report_dir``
in ``config/config.yaml``). With ``--fail-on-drift`` the exit code is 1 when the dataset drifts,
so the check can gate a scheduled job or a CI step.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.models.production import (
    BASE_DIR,
    CONFIG_PATH,
    build_inference_dataframe,
    load_production_model,
    load_production_settings,
    load_yaml_config,
)
from src.monitoring.drift import (
    STATUS_DRIFT,
    DriftThresholds,
    compute_drift,
    load_profile,
    write_report,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def run_drift_check(
    input_path: str | Path | None = None,
    *,
    output_dir: str | Path | None = None,
    name: str | None = None,
    score: bool = True,
    config_path: str | Path = CONFIG_PATH,
) -> dict[str, Any]:
    """Run a drift check on a file and write the JSON and Markdown reports."""
    settings = load_production_settings(config_path=config_path, workspace_root=BASE_DIR)
    drift_cfg = (load_yaml_config(config_path).get("monitoring") or {}).get("drift", {})

    if settings.reference_profile_path is None or not settings.reference_profile_path.exists():
        raise FileNotFoundError(
            f"Reference profile not found: {settings.reference_profile_path}. Run `make train`."
        )
    profile = load_profile(settings.reference_profile_path)

    path = Path(input_path) if input_path is not None else settings.input_path
    raw = _read_table(path)
    frame = build_inference_dataframe(
        raw,
        required_columns=settings.required_columns,
        optional_columns=settings.optional_columns,
    )

    probabilities = None
    if score:
        model = load_production_model(settings, prefer_local=True)
        probabilities = model.predict_proba(frame)[:, 1]

    report = compute_drift(
        profile,
        frame,
        probabilities,
        DriftThresholds.from_config(drift_cfg),
    )
    report["input_path"] = str(path)

    output_dir = Path(output_dir or BASE_DIR / drift_cfg.get("report_dir", "reports/drift"))
    name = name or f"drift_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    json_path, md_path = write_report(report, output_dir, name=name, title=f"Drift report: {path.name}")
    logger.info(
        "Drift status: %s (%d rows, %d drifted features). Reports: %s, %s",
        report["status"],
        report["n_rows"],
        len(report["drifted_features"]),
        json_path,
        md_path,
    )
    report["report_paths"] = {"json": str(json_path), "markdown": str(md_path)}
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check a batch of customers for data drift.")
    parser.add_argument("--input", dest="input_path", help="CSV/XLSX/Parquet file to check.")
    parser.add_argument("--output-dir", help="Directory for the JSON and Markdown reports.")
    parser.add_argument("--name", help="Report file name (without extension).")
    parser.add_argument(
        "--no-score",
        action="store_true",
        help="Skip scoring with the production model (input drift only).",
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with code 1 when dataset drift is detected.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    report = run_drift_check(
        args.input_path,
        output_dir=args.output_dir,
        name=args.name,
        score=not args.no_score,
    )
    print(Path(report["report_paths"]["markdown"]).read_text(encoding="utf-8"))
    if args.fail_on_drift and report["status"] == STATUS_DRIFT:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
