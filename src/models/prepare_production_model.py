"""Validate and prepare the pickled production artifact locally."""
# ruff: noqa: E402
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if sys.platform == "win32":
    # reconfigure() changes the encoding in place. Wrapping sys.stdout.buffer in a
    # new TextIOWrapper would close the shared buffer once the wrapper is
    # garbage-collected, which breaks pytest's output capture.
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.production import (
    CONFIG_PATH,
    BASE_DIR,
    load_production_model,
    load_production_settings,
    materialize_production_model,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and prepare the local production model.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Legacy parameter. Kept for compatibility; no effect on the local flow.",
    )
    return parser.parse_args()


def prepare_production_model(force_download: bool = True) -> Path:
    """Prepare the production model, downloading it from MLflow if needed.

    Args:
        force_download: If True, download the model from MLflow even if it exists locally.
                       Defaults to True so the model is always up to date.
    """
    settings = load_production_settings(CONFIG_PATH, workspace_root=BASE_DIR)
    local_artifact_dir = materialize_production_model(
        settings,
        force_download=force_download,
    )
    loaded_model = load_production_model(settings, prefer_local=True)

    logger.info("Active model: %s", settings.model_name)
    logger.info("Local artifact: %s", local_artifact_dir)
    logger.info("Production threshold: %.2f", settings.threshold)
    logger.info("Classe carregada: %s", type(loaded_model).__name__)

    return local_artifact_dir


if __name__ == "__main__":
    cli_args = parse_args()
    prepare_production_model(force_download=cli_args.force_download)
