# Telco Customer Churn - project commands
#
# First run:  make setup     (uv environment + Kaggle download + clean dataset)
# Then:       make api       and, in another terminal, make portal
# Run `make` or `make help` to list every command.
#
# Windows without make: python tasks.py <target>

DATASET  := yeanzc/telco-customer-churn-ibm-dataset
RAW_DIR  := data/raw
RAW_FILE := $(RAW_DIR)/Telco_customer_churn.xlsx

.DEFAULT_GOAL := help
.PHONY: help setup env data download ci lint format test clean \
        experiments experiment train inference api portal mlflow notebook jupyter \
        models promote rollback register-current drift drift-simulate shell \
        compose-build compose-up compose-experiment compose-setup compose-optuna compose-train \
        compose-down compose-monitoring compose-full compose-portal

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# --- First run --------------------------------------------------------------

setup: env data ## First run: install deps, download the dataset, build the clean dataset
	@echo ""
	@echo "Setup complete. Next: make api (and make portal in another terminal)."

env: ## Create the virtual environment (uv sync --extra dev)
	uv sync --extra dev

download: ## Download the IBM Telco dataset from Kaggle into data/raw (skips if present; needs ~/.kaggle/kaggle.json)
	@mkdir -p $(RAW_DIR) data/interim data/processed
	@if [ -f $(RAW_FILE) ]; then \
		echo "$(RAW_FILE) already exists, skipping download"; \
	else \
		uv run kaggle datasets download -d $(DATASET) -p $(RAW_DIR) --unzip; \
	fi

data: download ## Download (if needed) and build data/interim/telecom_clean.csv
	uv run python -m src.data.make_dataset

# --- Quality ----------------------------------------------------------------

ci: ## Same checks as the GitHub Actions workflow (locked install, lint, tests)
	uv sync --locked --extra dev
	uv run ruff check .
	uv run pytest

lint: ## Ruff
	uv run ruff check .

format: ## Ruff --fix + Black
	uv run ruff check . --fix
	uv run black .

test: ## Run the test suite
	uv run pytest tests/ -v

clean: ## Remove Python, notebook and tool caches
	find . -type d \( -name __pycache__ -o -name .ipynb_checkpoints -o -name .pytest_cache -o -name .ruff_cache \) -not -path "./.venv/*" -prune -exec rm -rf {} +

# --- Modelling --------------------------------------------------------------

experiments: ## Run every experiment suite and Optuna study, then materialize the best model
	uv run python run_setup.py

experiment: ## Run a single experiment (src.experimentation.run_experiment)
	uv run python -m src.experimentation.run_experiment

train: ## Train the production MLP and register it as a new model version
	uv run python run_train.py

inference: ## Score the interim data with the production model
	uv run python run_inference.py

# --- Model versions (MLflow Model Registry) ----------------------------------
# A running API picks up a CLI promotion with: curl -X POST localhost:8000/model/reload

models: ## List model versions and aliases
	uv run python -m src.models.registry list

promote: ## Serve a version: make promote VERSION=<n>
	uv run python -m src.models.registry promote $(VERSION)

rollback: ## Serve the previous champion again
	uv run python -m src.models.registry rollback

register-current: ## Adopt the model in models/production as a registry version
	uv run python -m src.models.registry register-current

# --- Monitoring ---------------------------------------------------------------

drift: ## Drift check on a batch: make drift INPUT=data/new_batch.csv
	uv run python -m src.monitoring.run_drift_check $(if $(INPUT),--input $(INPUT),)

drift-simulate: ## Run the drift detector on simulated shifts of the holdout
	uv run python scripts/simulate_drift.py

# --- Services ---------------------------------------------------------------

api: ## Start the FastAPI app at http://localhost:8000
	uv run uvicorn src.api.main:app --reload --host localhost --port 8000

portal: ## Start the Streamlit portal at http://localhost:8501 (needs make api)
	uv run --extra portal streamlit run portal/app.py

mlflow: ## Start the MLflow UI at http://localhost:5000
	uv run mlflow server --host localhost --port 5000 --backend-store-uri sqlite:///mlflow.db --allowed-hosts "localhost,localhost:5000"

notebook: ## Start JupyterLab
	uv run jupyter lab

jupyter: notebook ## Alias of notebook

shell: ## Bash shell in the dev container (docker compose service `dev`)
	docker compose up -d dev
	docker compose exec dev bash

# --- Docker Compose ---------------------------------------------------------

compose-build: ## Build the Docker images
	docker compose build

compose-experiment: ## Run one experiment in Docker
	docker compose up -d mlflow
	docker compose run --rm experiment

compose-setup: ## Run the experiment suites in Docker
	docker compose up -d mlflow
	docker compose run --rm setup

compose-optuna: ## Run an Optuna study in Docker
	docker compose up -d mlflow
	docker compose run --rm optuna

compose-train: ## Train and register a model version in Docker
	docker compose up -d mlflow
	docker compose run --rm train

compose-up: ## MLflow + API
	docker compose up -d mlflow api

compose-down: ## Stop the Docker stack
	docker compose down

compose-monitoring: ## Prometheus + Grafana
	docker compose up -d prometheus grafana

compose-full: ## MLflow + API + portal + Prometheus + Grafana
	docker compose up -d mlflow api portal prometheus grafana

compose-portal: ## API + portal
	docker compose up -d api portal
