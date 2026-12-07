.PHONY: env data lint format test ci drift drift-simulate portal compose-portal models promote rollback register-current experiment setup train inference api mlflow notebook \
        compose-build compose-up compose-experiment compose-setup compose-optuna compose-train compose-down compose-monitoring compose-full

env:
	uv sync --extra dev

# Same checks as the GitHub Actions workflow.
ci:
	uv sync --locked --extra dev
	uv run ruff check .
	uv run pytest

data:
	uv run python -m src.data.make_dataset

experiment:
	uv run python -m src.experimentation.run_experiment

train:
	uv run python run_train.py

setup:
	uv run python run_setup.py

lint:
	uv run ruff check .

format:
	uv run ruff check . --fix
	uv run black .

test:
	uv run pytest tests/ -v

inference:
	uv run python run_inference.py

# Streamlit front end at http://localhost:8501 (needs the API: make api)
portal:
	uv run --extra portal streamlit run portal/app.py

# Model versions (MLflow Model Registry). A running API reloads with: curl -X POST localhost:8000/model/reload
models:
	uv run python -m src.models.registry list

promote:
	uv run python -m src.models.registry promote $(VERSION)

rollback:
	uv run python -m src.models.registry rollback

register-current:
	uv run python -m src.models.registry register-current

# Drift check on a batch file: make drift INPUT=data/new_batch.csv
drift:
	uv run python -m src.monitoring.run_drift_check $(if $(INPUT),--input $(INPUT),)

# Run the detector on simulated shifts of the holdout customers
drift-simulate:
	uv run python scripts/simulate_drift.py

api:
	uv run uvicorn src.api.main:app --reload --host localhost --port 8000

notebook:
	uv run jupyter lab

mlflow:
	uv run mlflow server --host localhost --port 5000 --backend-store-uri sqlite:///mlflow.db --allowed-hosts "localhost,localhost:5000"

# --- Docker Compose ---
compose-build:
	docker compose build

compose-experiment:
	docker compose up -d mlflow
	docker compose run --rm experiment

compose-setup:
	docker compose up -d mlflow
	docker compose run --rm setup

compose-optuna:
	docker compose up -d mlflow
	docker compose run --rm optuna

compose-train:
	docker compose up -d mlflow
	docker compose run --rm train

compose-up:
	docker compose up -d mlflow api

compose-down:
	docker compose down

compose-monitoring:
	docker compose up -d prometheus grafana

compose-full:
	docker compose up -d mlflow api portal prometheus grafana

compose-portal:
	docker compose up -d api portal
