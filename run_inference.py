import os
import subprocess
import sys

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

ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def run_step(script_path):
    print(f"\n{'='*40}\nExecutando: {script_path}\n{'='*40}")
    result = subprocess.run([sys.executable, script_path], env=ENV)
    if result.returncode != 0:
        print(f"Fatal error running {script_path}. Aborting pipeline.")
        sys.exit(1)


if __name__ == "__main__":
    scripts = [
        "src/models/predict_model.py",
    ]
    for script in scripts:
        run_step(script)
    print("\n[+] INFERENCE COMPLETED SUCCESSFULLY!")
