"""
Setup pipeline: runs experiments, tuning and materialization in sequence:

1. Experiments: runs the experiment suites (base and allfeat) for MLP,
   Logistic Regression and XGBoost, logging everything to MLflow.

2. Optuna: runs hyperparameter optimization for each model.

3. Materialization: takes the best run_id from MLflow and materializes the
   production model in models/production/mlp_optuna/.

After that, `make api` and `make compose-full` work with no manual step.
"""
# ruff: noqa: E402
from __future__ import annotations

import os
import re
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse



def _force_utf8_stdio() -> None:
    """Make console output UTF-8 on Windows (cp1252 cannot print every char).

    Called only when run as a script, so importing this module (e.g. in tests)
    leaves the caller's streams untouched.
    """
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


_in_venv = sys.prefix != sys.base_prefix or bool(os.environ.get("RUNNING_IN_DOCKER"))
if not _in_venv:
    print(
        "ERROR: the virtual environment is not active.\n"
        "Activate it before running:\n"
        "  PowerShell : .venv\\Scripts\\Activate.ps1\n"
        "  Git Bash   : source .venv/Scripts/activate\n"
        "  Bash/Mac   : source .venv/bin/activate"
    )
    sys.exit(1)

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"
EXPERIMENTS_DIR = BASE_DIR / "config" / "experiments"

sys.path.insert(0, str(BASE_DIR))

from src.experimentation.run_experiment import load_config
from src.experimentation.run_experiment_suite import run_experiment_suite
from src.experimentation.run_optuna import run_optuna
from src.models.prepare_production_model import prepare_production_model


EXPERIMENT_SUITES: list[list[str]] = [
    [
        "base_exp_mlp.yaml",
        "base_exp_reglog.yaml",
        "base_exp_xgb.yaml",
    ],
    [
        "allfeat_exp_mlp.yaml",
        "allfeat_exp_reglog.yaml",
        "allfeat_exp_xgb.yaml",
    ],
]

OPTUNA_CONFIGS: list[str] = [
    "optuna_mlp.yaml",
    "optuna_xgb.yaml",
    "optuna_reglog.yaml",
]

DEFAULT_LOCAL_MLFLOW_URI = "http://localhost:5000"


def _resolve_experiment_paths(file_names: list[str]) -> list[str]:
    return [str((EXPERIMENTS_DIR / file_name).resolve()) for file_name in file_names]


def _has_local_mlflow_server(tracking_uri: str = DEFAULT_LOCAL_MLFLOW_URI) -> bool:
    parsed = urlparse(tracking_uri)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "localhost",
        "127.0.0.1",
    }:
        return False

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((parsed.hostname, port), timeout=0.5):
            return True
    except OSError:
        return False


def _bootstrap_tracking_uri() -> str | None:
    env_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_tracking_uri:
        return env_tracking_uri

    if os.environ.get("RUNNING_IN_DOCKER"):
        return None

    if _has_local_mlflow_server():
        os.environ["MLFLOW_TRACKING_URI"] = DEFAULT_LOCAL_MLFLOW_URI
        print(
            "Local MLflow detected at "
            f"{DEFAULT_LOCAL_MLFLOW_URI}; logging runs to that server."
        )
        return DEFAULT_LOCAL_MLFLOW_URI

    return None


def execute_setup() -> None:
    _bootstrap_tracking_uri()

    for suite_file_names in EXPERIMENT_SUITES:
        config_paths = _resolve_experiment_paths(suite_file_names)
        print(f"\nRunning suite: {', '.join(Path(path).name for path in config_paths)}")
        run_experiment_suite(config_paths=config_paths)

    for config_name in OPTUNA_CONFIGS:
        config_path = (EXPERIMENTS_DIR / config_name).resolve()
        print(f"\nRunning Optuna: {config_path.name}")
        config = load_config(config_path)
        run_optuna(config, config_path=config_path)


def extract_best_run_id() -> str | None:
    """Return the run_id of the best model in the production experiment."""
    print(f"\n{'=' * 40}\nExtracting the best model run_id\n{'=' * 40}")
    _bootstrap_tracking_uri()

    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        from src.utils.exp import resolve_tracking_uri

        config = _load_config()
        env_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        tracking_uri = resolve_tracking_uri(
            env_tracking_uri
            or config.get("mlflow", {}).get("tracking_uri", "sqlite:///mlflow.db"),
            workspace_root=BASE_DIR,
        )
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)

        # Try to find the production experiment
        possible_names = [
            "churn-baseline",
            "Churn_Prediction_Pipeline",
            "churn_prediction_pipeline",
            "mlp_optuna",
            "optuna-mlp",
        ]

        experiment = None
        for name in possible_names:
            experiment = client.get_experiment_by_name(name)
            if experiment is not None:
                print(f"MLflow experiment found: {name}")
                break

        if experiment is None:
            all_experiments = mlflow.search_experiments()
            exp_names = [e.name for e in all_experiments]
            print(f"Experiment not found. Available experiments: {exp_names}")
            return None

        # Get the most recent run with the best metric
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.f1_score DESC", "start_time DESC"],
            max_results=1,
        )

        if not runs:
            # Fallback: any run
            runs = client.search_runs(
                experiment_ids=[experiment.experiment_id],
                order_by=["start_time DESC"],
                max_results=1,
            )

        if not runs:
            print(f"No run found in '{experiment.name}'.")
            return None

        run_id = runs[0].info.run_id
        print(f"Best run_id: {run_id}")
        return run_id

    except Exception as e:
        print(f"Error extracting run_id: {e}")
        return None


def update_config_with_run_id(run_id: str) -> None:
    """Update config.yaml with the run_id of the production model."""
    print(f"\n{'=' * 40}\nUpdating config/config.yaml\n{'=' * 40}")

    content = CONFIG_PATH.read_text(encoding="utf-8")

    # Add or update the source section when a run_id pattern exists
    if "run_id:" in content:
        content = re.sub(r"(run_id:\s*)\S+", f"run_id: {run_id}", content)
    else:
        # Add run_id to the production.models.mlp_optuna_prod section
        content = re.sub(
            r"(active_model: mlp_optuna_prod\n)",
            f"active_model: mlp_optuna_prod\n  source:\n    run_id: {run_id}\n",
            content,
        )

    # Update model_uri if present
    if "model_uri:" in content:
        content = re.sub(
            r"(model_uri:\s*)runs:/[^\s/]+/model",
            f"model_uri: runs:/{run_id}/model",
            content,
        )

    CONFIG_PATH.write_text(content, encoding="utf-8")
    print(f"run_id updated: {run_id}")
    if "model_uri:" in content:
        print(f"model_uri: runs:/{run_id}/model")


def _load_config() -> dict:
    """Load the main config.yaml."""
    import yaml

    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def materialize_models() -> None:
    """Materialize the production models from MLflow."""
    print("\nMaterializing production models...")
    _bootstrap_tracking_uri()

    # Try to extract the run_id first
    run_id = extract_best_run_id()
    if run_id:
        update_config_with_run_id(run_id)

    # Materialize the model (download from MLflow if needed)
    try:
        prepare_production_model(force_download=True)
        print("[+] Models materialized successfully!")
    except FileNotFoundError as e:
        print(f"[!] Model not found: {e}")
        print("    Run the experiments first or check MLflow.")
    except Exception as e:
        print(f"[!] Materialization error: {e}")


if __name__ == "__main__":
    _force_utf8_stdio()
    execute_setup()
    materialize_models()
    print("\n[+] SETUP COMPLETED SUCCESSFULLY!")
    print("\nNext steps:")
    print("  To use locally (without Docker):")
    print("    make api          # Start the local API")
    print("\n  To use with Docker:")
    print("    1. make compose-build   # Build the Docker images")
    print("    2. make compose-full    # Start the full stack (API + MLflow + monitoring)")
