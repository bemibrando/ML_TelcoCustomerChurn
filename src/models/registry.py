"""Model versioning with the MLflow Model Registry: register, promote, roll back.

Every trained model is registered as a new version of one registered model, together with
the files the API needs to serve it (`serving_metadata.json` with its threshold and
`reference_profile.json` for drift). Aliases say which version does what:

- `champion`: the version being served;
- `challenger`: the newest version, waiting to be promoted;
- `previous`: the champion before the last promotion, the rollback target.

Promoting a version first copies it from MLflow into `models/production/` (the folder the API
loads) and only then moves the `champion` alias, so a failed copy changes nothing.

CLI:
    python -m src.models.registry list
    python -m src.models.registry promote 3
    python -m src.models.registry rollback
    python -m src.models.registry register-current   # adopt the model already in models/production
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import yaml

from src.models.production import (
    BASE_DIR,
    CONFIG_PATH,
    ProductionModelSettings,
    load_production_settings,
    load_yaml_config,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL_NAME = "telco-churn-mlp"
EXPERIMENT_NAME = "production-models"
CHAMPION = "champion"
CHALLENGER = "challenger"
PREVIOUS = "previous"
SERVING_ARTIFACTS = "serving"
METRIC_TAGS = ("cv_pr_auc", "cv_roc_auc", "oof_recall", "oof_precision", "roi")


class RegistryError(RuntimeError):
    """The registry is unreachable or the requested version or alias does not exist."""


def registered_model_name(config: Mapping[str, Any] | None = None) -> str:
    config = config if config is not None else load_yaml_config(CONFIG_PATH)
    return ((config.get("production") or {}).get("registry") or {}).get("model_name", DEFAULT_MODEL_NAME)


def tracking_uri(config: Mapping[str, Any] | None = None) -> str:
    """MLFLOW_TRACKING_URI if set, else config.yaml's mlflow.tracking_uri (sqlite made absolute)."""
    if os.environ.get("MLFLOW_TRACKING_URI"):
        return os.environ["MLFLOW_TRACKING_URI"]
    config = config if config is not None else load_yaml_config(CONFIG_PATH)
    uri = (config.get("mlflow") or {}).get("tracking_uri", "sqlite:///mlflow.db")
    if uri.startswith("sqlite:///") and not Path(uri.replace("sqlite:///", "", 1)).is_absolute():
        uri = f"sqlite:///{(BASE_DIR / uri.replace('sqlite:///', '', 1)).as_posix()}"
    return uri


def _client():
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def version_metrics(experiment_config: Mapping[str, Any]) -> dict[str, float]:
    """The headline numbers recorded with each version (CV and out-of-fold threshold metrics)."""
    cv = (experiment_config.get("optuna_result") or {}).get("best_metrics") or {}
    oof = (experiment_config.get("threshold_optimization") or {}).get("best_metrics") or {}
    candidates = {
        "cv_pr_auc": cv.get("pr_auc_mean"),
        "cv_roc_auc": cv.get("roc_auc_mean"),
        "oof_recall": oof.get("recall"),
        "oof_precision": oof.get("precision"),
        "roi": oof.get("roi"),
    }
    return {key: float(value) for key, value in candidates.items() if value is not None}


def _display_uri(uri: str) -> str:
    """A tracking URI safe to show to API clients (no local file system path)."""
    if uri.startswith("sqlite:"):
        return f"sqlite (local file {Path(uri.split('///', 1)[-1]).name})"
    return uri


def _alias_version(client, name: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except Exception:  # noqa: BLE001 - alias not set (or model not registered yet)
        return None


# ---------------------------------------------------------------------------
# Register
# ---------------------------------------------------------------------------


def register_bundle(
    bundle_dir: Path,
    *,
    threshold: float,
    metrics: Mapping[str, float],
    params: Mapping[str, Any] | None = None,
    source_config: str | None = None,
    description: str | None = None,
) -> str:
    """Log a served-model bundle (model.pkl + serving files) as a new registry version.

    The new version gets the `challenger` alias. Returns its version number.
    """
    import mlflow
    from mlflow import sklearn as mlflow_sklearn

    client = _client()
    name = registered_model_name()
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME)
    mlflow.set_experiment(EXPERIMENT_NAME)

    model = joblib.load(bundle_dir / "model.pkl")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with mlflow.start_run(run_name=f"production-model-{stamp}"):
        mlflow.log_param("threshold", threshold)
        if source_config:
            mlflow.log_param("source_config", source_config)
        for key, value in (params or {}).items():
            mlflow.log_param(f"model_{key}", value)
        if metrics:
            mlflow.log_metrics(dict(metrics))
        info = mlflow_sklearn.log_model(
            model,
            name="model",
            serialization_format=mlflow_sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            registered_model_name=name,
        )
        for file_name in ("serving_metadata.json", "reference_profile.json"):
            if (bundle_dir / file_name).exists():
                mlflow.log_artifact(str(bundle_dir / file_name), artifact_path=SERVING_ARTIFACTS)

    version = str(info.registered_model_version)
    client.set_model_version_tag(name, version, "threshold", f"{threshold:.4f}")
    for key in METRIC_TAGS:
        if key in metrics:
            client.set_model_version_tag(name, version, key, f"{metrics[key]:.4f}")
    if description:
        client.update_model_version(name, version, description=description)
    client.set_registered_model_alias(name, CHALLENGER, version)
    logger.info("Registered %s version %s (challenger)", name, version)
    return version


def has_champion() -> bool:
    client = _client()
    return _alias_version(client, registered_model_name(), CHAMPION) is not None


# ---------------------------------------------------------------------------
# Serve: copy a version into models/production
# ---------------------------------------------------------------------------


def materialize_version(version: str, settings: ProductionModelSettings) -> dict[str, Any]:
    """Copy a registered version into the folder the API loads; returns its serving metadata."""
    from mlflow import sklearn as mlflow_sklearn

    client = _client()
    name = registered_model_name()
    try:
        model_version = client.get_model_version(name, str(version))
    except Exception as exc:  # noqa: BLE001
        raise RegistryError(f"{name} has no version {version}") from exc

    staging = Path(tempfile.mkdtemp(prefix="churn-model-"))
    try:
        model = mlflow_sklearn.load_model(f"models:/{name}/{version}")
        client.download_artifacts(model_version.run_id, SERVING_ARTIFACTS, str(staging))
        metadata_file = staging / SERVING_ARTIFACTS / "serving_metadata.json"
        metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.exists() else {}
        metadata.update(
            {
                "model_version": str(version),
                "registered_model": name,
                "run_id": model_version.run_id,
                "materialized_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        if "threshold" not in metadata and model_version.tags.get("threshold"):
            metadata["threshold"] = float(model_version.tags["threshold"])

        settings.model_path.parent.mkdir(parents=True, exist_ok=True)
        # Write next to the target and swap, so the API never reads a half-written file.
        tmp_model = settings.model_path.with_suffix(".pkl.tmp")
        joblib.dump(model, tmp_model)
        os.replace(tmp_model, settings.model_path)
        profile_file = staging / SERVING_ARTIFACTS / "reference_profile.json"
        if profile_file.exists() and settings.reference_profile_path is not None:
            shutil.copyfile(profile_file, settings.reference_profile_path)
        settings.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    logger.info("Materialized %s version %s into %s", name, version, settings.model_path.parent)
    return metadata


def promote(version: str, settings: ProductionModelSettings | None = None) -> dict[str, Any]:
    """Serve `version`: copy it into models/production, then move the `champion` alias."""
    settings = settings or load_production_settings()
    client = _client()
    name = registered_model_name()
    version = str(version)
    current = _alias_version(client, name, CHAMPION)

    metadata = materialize_version(version, settings)
    client.set_registered_model_alias(name, CHAMPION, version)
    if current and current != version:
        client.set_registered_model_alias(name, PREVIOUS, current)
    if _alias_version(client, name, CHALLENGER) == version:
        client.delete_registered_model_alias(name, CHALLENGER)
    client.set_model_version_tag(name, version, "promoted_at", metadata["materialized_at"])
    logger.info("%s version %s is now the champion (was %s)", name, version, current)
    return {"champion": version, "previous": current if current != version else None, "metadata": metadata}


def rollback(settings: ProductionModelSettings | None = None) -> dict[str, Any]:
    """Serve the `previous` champion again."""
    client = _client()
    previous = _alias_version(client, registered_model_name(), PREVIOUS)
    if previous is None:
        raise RegistryError("No previous champion to roll back to.")
    return promote(previous, settings)


def list_versions() -> dict[str, Any]:
    """All versions, newest first, with their aliases, threshold and headline metrics."""
    client = _client()
    name = registered_model_name()
    try:
        versions = client.search_model_versions(f"name='{name}'")
    except Exception as exc:  # noqa: BLE001
        raise RegistryError(f"Could not reach the model registry at {tracking_uri()}: {exc}") from exc

    aliases = {alias: _alias_version(client, name, alias) for alias in (CHAMPION, CHALLENGER, PREVIOUS)}
    rows = []
    for mv in sorted(versions, key=lambda v: int(v.version), reverse=True):
        tags = dict(mv.tags or {})
        rows.append(
            {
                "version": str(mv.version),
                # search results do not carry aliases on every backend: derive them
                "aliases": [alias for alias, value in aliases.items() if value == str(mv.version)],
                "created_at": datetime.fromtimestamp(mv.creation_timestamp / 1000, timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "run_id": mv.run_id,
                "description": mv.description or "",
                "threshold": float(tags["threshold"]) if "threshold" in tags else None,
                "metrics": {key: float(tags[key]) for key in METRIC_TAGS if key in tags},
                "promoted_at": tags.get("promoted_at"),
            }
        )
    return {
        "registered_model": name,
        "tracking_uri": _display_uri(tracking_uri()),
        "champion": aliases[CHAMPION],
        "challenger": aliases[CHALLENGER],
        "previous": aliases[PREVIOUS],
        "versions": rows,
    }


def register_current(settings: ProductionModelSettings | None = None) -> str:
    """Adopt the model already in models/production as a version and make it the champion."""
    settings = settings or load_production_settings()
    if not settings.model_path.exists():
        raise RegistryError(f"No model at {settings.model_path}; run `make train` first.")
    metadata = json.loads(settings.metadata_path.read_text(encoding="utf-8")) if settings.metadata_path.exists() else {}
    source = metadata.get("source_experiment_config")
    experiment = {}
    if source and (BASE_DIR / source).exists():
        experiment = yaml.safe_load((BASE_DIR / source).read_text(encoding="utf-8")) or {}

    bundle = Path(tempfile.mkdtemp(prefix="churn-bundle-"))
    try:
        shutil.copyfile(settings.model_path, bundle / "model.pkl")
        if settings.metadata_path.exists():
            shutil.copyfile(settings.metadata_path, bundle / "serving_metadata.json")
        if settings.reference_profile_path is not None and settings.reference_profile_path.exists():
            shutil.copyfile(settings.reference_profile_path, bundle / "reference_profile.json")
        version = register_bundle(
            bundle,
            threshold=float(metadata.get("threshold", settings.threshold)),
            metrics=version_metrics(experiment),
            params=(experiment.get("model") or {}).get("params"),
            source_config=source,
            description="Adopted from models/production",
        )
    finally:
        shutil.rmtree(bundle, ignore_errors=True)
    promote(version, settings)
    return version


def _main() -> None:
    parser = argparse.ArgumentParser(description="Manage served model versions (MLflow Model Registry).")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List versions and aliases.")
    promote_parser = sub.add_parser("promote", help="Serve a version (make it the champion).")
    promote_parser.add_argument("version")
    sub.add_parser("rollback", help="Serve the previous champion again.")
    sub.add_parser("register-current", help="Register the model in models/production and make it the champion.")
    args = parser.parse_args()

    if args.command == "list":
        state = list_versions()
        print(f"{state['registered_model']} at {state['tracking_uri']}")
        print(f"champion={state['champion']}  challenger={state['challenger']}  previous={state['previous']}")
        for row in state["versions"]:
            metrics = ", ".join(f"{k}={v:.3f}" for k, v in row["metrics"].items())
            print(f"  v{row['version']:>3}  {','.join(row['aliases']) or '-':<20} threshold={row['threshold']}  {metrics}")
    elif args.command == "promote":
        print(json.dumps(promote(args.version), indent=2))
    elif args.command == "rollback":
        print(json.dumps(rollback(), indent=2))
    else:
        print(f"Registered and promoted version {register_current()}")
    print("A running API picks the new version up with POST /model/reload (or a restart).")


if __name__ == "__main__":
    _main()
