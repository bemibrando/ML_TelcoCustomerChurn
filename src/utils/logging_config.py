"""Central structured-logging configuration for the project."""

import io
import logging
import sys


def _utf8_stdout() -> io.TextIOWrapper:
    """Return stdout with UTF-8 encoding (needed on Windows with cp1252)."""
    if hasattr(sys.stdout, "buffer"):
        return io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    return sys.stdout


def get_logger(name: str) -> logging.Logger:
    """Return a logger configured with a UTF-8 stdout handler."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False  # avoid duplicate output via the root logger (MLflow, etc.)
    handler = logging.StreamHandler(_utf8_stdout())
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    return logger
