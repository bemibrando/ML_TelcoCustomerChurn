# Telco Customer Churn - project commands
#
# Run these from the host. Every Python command runs inside the Docker
# container, so the only things you need locally are Docker and make.
#
# First run:  make setup     then:  make jupyter

SERVICE  := eda
COMPOSE  := docker compose
EXEC     := $(COMPOSE) exec -T $(SERVICE)
EXEC_TTY := $(COMPOSE) exec $(SERVICE)

DATASET  := yeanzc/telco-customer-churn-ibm-dataset
RAW_DIR  := data/raw
RAW_FILE := $(RAW_DIR)/Telco_customer_churn.xlsx

.DEFAULT_GOAL := help
.PHONY: help setup build up down restart shell install data jupyter test lint format clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

setup: up install data ## First run: build and start the container, install deps, download data
	@echo ""
	@echo "Setup complete. Start Jupyter with: make jupyter"

# --- Container -------------------------------------------------------------

build: ## Build the Docker image
	$(COMPOSE) build

up: ## Build (if needed) and start the container in the background
	$(COMPOSE) up -d --build

down: ## Stop and remove the container
	$(COMPOSE) down

restart: down up ## Restart the container

shell: ## Open a bash shell inside the container
	$(EXEC_TTY) bash

# --- Project ---------------------------------------------------------------

install: ## Install the project and dev tools (editable) inside the container
	$(EXEC) pip install -e ".[dev]"

data: ## Download the IBM Telco dataset from Kaggle into data/raw (skips if present)
	$(EXEC) sh -c '\
		mkdir -p $(RAW_DIR) data/interim data/processed && \
		if [ -f $(RAW_FILE) ]; then \
			echo "$(RAW_FILE) already exists, skipping download"; \
		else \
			kaggle datasets download -d $(DATASET) -p $(RAW_DIR) --unzip; \
		fi'

jupyter: ## Start JupyterLab at http://localhost:8888
	$(EXEC_TTY) jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root

# --- Quality ---------------------------------------------------------------

test: ## Run the test suite
	$(EXEC) sh -c 'pytest; code=$$?; [ $$code -eq 5 ] && echo "No tests collected yet" && exit 0; exit $$code'

lint: ## Check code style with ruff and black
	$(EXEC) ruff check .
	$(EXEC) black --check .

format: ## Auto-format code with ruff and black
	$(EXEC) ruff check --fix .
	$(EXEC) black .

clean: ## Remove Python and notebook caches
	$(EXEC) sh -c 'find . -type d \( -name __pycache__ -o -name .ipynb_checkpoints -o -name .pytest_cache -o -name .ruff_cache \) -prune -exec rm -rf {} +'
