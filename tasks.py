"""
Makefile alternative for Git Bash / Windows without make installed.

Usage:
    python tasks.py <target>

Available targets:
    lint          ruff check .
    test          pytest tests/ -v
    train         python run_train.py
    inference     python run_inference.py
    api           uvicorn src.api.main:app --reload --host localhost --port 8080
    docker-build  docker build -t churn-api:latest .
    docker-run    docker run -p 8080:8080 churn-api:latest
"""

import subprocess
import sys

PY = sys.executable  # use the Python of the current venv


TASKS = {
    "lint": [PY, "-m", "ruff", "check", "."],
    "test": [PY, "-m", "pytest", "tests/", "-v"],
    "train": [PY, "run_train.py"],
    "experiments": [PY, "run_setup.py"],
    "data": [PY, "-m", "src.data.make_dataset"],
    "inference": [PY, "run_inference.py"],
    "drift": [PY, "-m", "src.monitoring.run_drift_check"],
    "models": [PY, "-m", "src.models.registry", "list"],
    "rollback": [PY, "-m", "src.models.registry", "rollback"],
    "register-current": [PY, "-m", "src.models.registry", "register-current"],
    "portal": [PY, "-m", "streamlit", "run", "portal/app.py"],
    "drift-simulate": [PY, "scripts/simulate_drift.py"],
    "api": [
        PY,
        "-m",
        "uvicorn",
        "src.api.main:app",
        "--reload",
        "--host",
        "localhost",
        "--port",
        "8080",
    ],
    "docker-build": ["docker", "build", "-t", "churn-api:latest", "."],
    "docker-run": ["docker", "run", "-p", "8080:8080", "churn-api:latest"],
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        print(__doc__)
        sys.exit(0)

    target = sys.argv[1]
    cmd = TASKS[target]
    print(f"[tasks] {' '.join(str(c) for c in cmd)}")
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
