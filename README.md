# Telco Customer Churn

[![CI/CD](https://github.com/bemibrando/ML_TelcoCustomerChurn/actions/workflows/ci.yml/badge.svg)](https://github.com/bemibrando/ML_TelcoCustomerChurn/actions/workflows/ci.yml)

End-to-end machine learning pipeline to predict customer churn at a telecom operator.

The project covers EDA, feature engineering, model experimentation (Logistic Regression, XGBoost
and a PyTorch MLP tuned with Optuna), experiment tracking with MLflow, an economic (ROI-based)
threshold choice, a batch inference API with FastAPI, a Streamlit front end, monitoring and drift
detection with Prometheus + Grafana, CI/CD with GitHub Actions, and containerisation with Docker.

![Churn Portal: retention levers for one customer](docs/images/portal_retention_levers.jpg)

- **Project plan and status:** [docs/ROADMAP.md](docs/ROADMAP.md)
- **Problem framing:** [ML Canvas](docs/ml_canvas.html) · **Model:** [Model Card](docs/model_card.md)

---

## Key findings

From the [EDA](docs/EDA.md):

- The churn rate is **26.5%** (7,043 customers, all in California).
- Churn concentrates in **new customers on month-to-month contracts with fiber internet**, no
  protection/support services (`Online Security`, `Tech Support`) and paying by **electronic check**.
- `Gender` and `Phone Service` carry almost no signal; `City` has signal but 1,129 categories.
- `Churn Reason` is post-event (leakage). `Churn Score` and `CLTV` need care: `CLTV` is used as
  business metadata for the economic evaluation, not as a feature.

From the experiments ([notebook 02](notebooks/02_experimentation.ipynb),
[notebook 03](notebooks/03_mvp_model.ipynb)):

- The production candidate is an **MLP tuned with Optuna** (44 selected features, `tanh`,
  hidden size 40), with a mean CV PR-AUC of 0.69 and ROC-AUC of 0.86 (holdout: 0.67 / 0.85).
- `Churn Score` (IBM's own model output) is **excluded**: it raised PR-AUC to 0.94 but is not
  available at prediction time. See [model card](docs/model_card.md) v2.0.
- The decision threshold is chosen by **campaign ROI** (cost per contact × retention rate), not
  fixed at 0.5. The current production threshold is **0.21**: it reaches 96% of churners while
  contacting ~62% of customers, for an ROI of about 1.27.
- Known limitation: lower recall for customers **with dependents**; see the fairness section of
  the [model card](docs/model_card.md).

---

## Quick start

> **Prerequisites:** Python 3.11+, [`uv`](https://docs.astral.sh/uv/), `make` (Windows: `choco
> install make` or Git Bash, or use `python tasks.py <target>`), Docker Desktop for the container
> stack, and a Kaggle API token at `~/.kaggle/kaggle.json` (Kaggle → Settings → API → *Create New
> Token*), used only to download the dataset.

1. First run: install the environment, download the dataset and build the clean dataset:

   ```bash
   make setup   # = make env + make data
   ```

   `make data` downloads [`yeanzc/telco-customer-churn-ibm-dataset`](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset)
   into `data/raw/` (skipped if the file is already there) and builds
   `data/interim/telecom_clean.csv`. Run `make` or `make help` to list every command.

2. Run the experiments, tuning and production-model materialization:

   ```bash
   make mlflow        # in a separate terminal: MLflow UI at http://localhost:5000
   make experiments   # experiment suites -> Optuna -> materialize models/production/
   ```

4. Serve the API and the front end, locally or with Docker:

   ```bash
   make api                                  # http://localhost:8000/docs
   make portal                               # second terminal: http://localhost:8501
   # or
   make compose-build && make compose-full   # MLflow + API + portal + Prometheus + Grafana
   ```

> **Why is a `run_id` stored in `config/config.yaml`?** The production model is tracked by MLflow:
> the `run_id` points to the exact run that produced it. A freshly cloned repository has a
> `run_id` from another environment that does not exist in your local MLflow. Run `make experiments`
> to create and register your own run; it updates `config.yaml` for you.

### All commands

| Command | What it does |
|---|---|
| `make env` | Create the virtual environment (`uv sync --extra dev`) |
| `make setup` | First run: `make env` + `make data` |
| `make data` | Download the dataset from Kaggle if missing, then build `data/interim/telecom_clean.csv` |
| `make experiments` | Run every experiment suite and Optuna study, then materialize the production model |
| `make experiment` | Run a single experiment (`src.experimentation.run_experiment`) |
| `make train` | Train the production MLP and register it as a new version (first one is served) |
| `make models` / `make promote VERSION=n` / `make rollback` | List, serve or roll back model versions |
| `make inference` | Score the interim data with the production model |
| `make drift` | Drift check on a batch (`INPUT=path.csv`; default: interim data) |
| `make drift-simulate` | Run the drift detector on simulated shifts of the holdout |
| `make api` | Start the FastAPI app at http://localhost:8000 |
| `make portal` | Start the Streamlit front end at http://localhost:8501 (needs the API) |
| `make mlflow` | Start the MLflow UI at http://localhost:5000 |
| `make notebook` / `make jupyter` | Start JupyterLab |
| `make shell` | Bash shell in the dev container |
| `make lint` / `make format` | Ruff / Ruff + Black |
| `make test` | Run the test suite |
| `make ci` | Run the same checks as CI (locked install, lint, tests) |
| `make compose-full` | MLflow + API + portal + Prometheus + Grafana in Docker |
| `make compose-portal` | API + portal in Docker |
| `make compose-down` | Stop the Docker stack |

### Interfaces

| Service | URL | Credentials |
|---|---|---|
| Churn Portal (front end) | http://localhost:8501 | — |
| API (Swagger) | http://localhost:8000/docs | — |
| API metrics | http://localhost:8000/metrics | — |
| MLflow UI | http://localhost:5000 | — |
| Prometheus | http://localhost:9090 | — |
| Grafana | http://localhost:3000 | `admin` / `admin` |

---

## Project structure

```
.
├── config/
│   ├── config.yaml            # main config: features, MLflow, production model
│   ├── best_params.yaml       # best MLP hyperparameters + production threshold
│   └── experiments/           # experiment, suite and Optuna YAMLs
├── data/{raw,interim,processed,external}/
├── docs/                      # roadmap, ML canvas, model card, EDA, KPIs, plans
├── models/production/         # materialized production model (generated)
├── monitoring/                # Prometheus config + alerts, Grafana dashboards
├── portal/                    # Streamlit front end (HTTP client of the API)
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_experimentation.ipynb   # baselines, FE rounds, feature selection, tuning
│   └── 03_mvp_model.ipynb         # economics, threshold, fairness, SHAP, serialization
├── src/
│   ├── api/                   # FastAPI: main, schemas, predictor, Prometheus metrics
│   ├── data/                  # make_dataset, cleaning, splitting
│   ├── evaluation/            # technical metrics
│   ├── experimentation/       # YAML-driven experiments, suites, Optuna, threshold optimisation
│   ├── features/              # FeatureEngineerTransformer, GeoTransformer, encoders
│   ├── models/                # MLP, training, production serving helpers, batch prediction
│   ├── monitoring/            # drift detection: reference profile, PSI, API monitor, batch CLI
│   └── utils/                 # EDA/plot/stat helpers, MLflow + Optuna helpers, logging
├── tests/                     # pytest suite
├── Dockerfile · docker-compose.yml · entrypoint.sh
├── Makefile · tasks.py        # task shortcuts (tasks.py for Windows without make)
└── run_setup.py · run_train.py · run_inference.py
```

---

## Workflows

### 1. Experimentation

`make experiments` runs the experiment suites (base and all-features, for MLP, Logistic Regression and
XGBoost), the Optuna studies, and then picks the best MLflow run and materializes it. For
interactive work, use the notebooks (start `make mlflow` first). The methodology is described in
[docs/experimentation.md](docs/experimentation.md) and [docs/exp_doc.md](docs/exp_doc.md); the
MLflow layout in [docs/MLflow_exp.md](docs/MLflow_exp.md).

### 2. Training and model versions

`make train` trains the MLP from `config/best_mlp_threshold_params.yaml` (the Optuna result plus
the ROI threshold) on all customers and **registers it as a new version** in the MLflow Model
Registry (`telco-churn-mlp`), with its threshold, metrics and drift reference. The very first
version is served at once; later ones wait as the **challenger**:

| Command | What it does |
|---|---|
| `make models` | List versions with their aliases (`champion`, `challenger`, `previous`) and metrics |
| `make promote VERSION=3` | Serve version 3: copy it into `models/production/`, move `champion`, keep the old one as `previous` |
| `make rollback` | Serve the `previous` champion again |
| `make register-current` | Adopt a model already in `models/production/` as a version (one-off migration) |

A running API picks the change up with `POST /model/reload`; promoting from the API or the
portal's **Model → Versions** tab reloads it automatically. Each prediction reports the
`model_version` that produced it. Set `API_ADMIN_TOKEN` to require an `X-Admin-Token` header on
promote, rollback and reload (the portal sends `PORTAL_API_ADMIN_TOKEN`).

The registry is wherever `MLFLOW_TRACKING_URI` points: the local `mlflow.db` by default, the
`mlflow` service in Docker (`make compose-train` registers there). To skip the registry, run
`python run_train.py --no-register`; add `--promote` to serve the new version immediately.

### 3. Batch inference

`make inference` scores the interim data with the materialized production model and writes the
predictions configured in `config.yaml`.

### 4. API

| Method | Route | Description |
|---|---|---|
| `GET` | `/health` | Checks that the API and the model are available |
| `GET` | `/model/info` | What is served: inputs, hyperparameters, CV metrics, threshold economics, drift reference |
| `GET` | `/models` | Registered versions with aliases and metrics, and the version being served |
| `POST` | `/models/{version}/promote` | Serve a version (copy from the registry, move `champion`, reload) |
| `POST` | `/models/rollback` | Serve the previous champion again |
| `POST` | `/model/reload` | Reload `models/production/` (after a CLI promotion) |
| `POST` | `/predict` | Batch prediction: takes a list of customers, returns probability and label (`?track=false` keeps what-if calls out of drift monitoring) |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/monitoring/drift` | Latest drift check on recent requests (`?refresh=true` to recompute) |
| `POST` | `/monitoring/drift/check` | Drift check for a given batch, without adding it to the live window |

Every request is validated by Pydantic v2 (HTTP **422** on error). Numeric fields
(`Tenure Months`, `Monthly Charges`, `Total Charges`) must be `>= 0`; `CLTV` is optional
(economic metadata, not a model input), and categorical
fields only accept the values in the IBM Telco dataset. This matters because the model was
trained with one-hot encoding of these exact categories: an unknown value would silently become
an all-zero column and corrupt the prediction.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "records": [{
      "Gender": "Male", "Senior Citizen": "No", "Partner": "Yes", "Dependents": "No",
      "Tenure Months": 24, "Phone Service": "Yes", "Multiple Lines": "No",
      "Internet Service": "Fiber optic", "Online Security": "No", "Online Backup": "No",
      "Device Protection": "No", "Tech Support": "No", "Streaming TV": "Yes",
      "Streaming Movies": "Yes", "Contract": "Month-to-month", "Paperless Billing": "Yes",
      "Payment Method": "Electronic check", "Monthly Charges": 85.0,
      "Total Charges": 2040.0, "CLTV": 3500
    }]
  }'
```

```json
{
  "model": "MLP Optuna",
  "threshold": 0.21,
  "n_records": 1,
  "predictions": [{ "churn_probability": 0.8861, "churn_label": 1 }]
}
```

A Postman collection with example customers is in
[docs/churn_api.postman_collection.json](docs/churn_api.postman_collection.json). The deployment
design is in [docs/batch_deploy_architecture.md](docs/batch_deploy_architecture.md).

### 5. Monitoring

The API exposes `/metrics` via `prometheus-fastapi-instrumentator` plus custom churn metrics
(`churn_predictions_total`, `churn_probability`, latency and error counters). Prometheus scrapes
every 15 s, alert rules live in `monitoring/alerts.yml`, and Grafana provisions the
"Churn API — Monitoring" dashboard automatically. See
[docs/monitoring_plan.md](docs/monitoring_plan.md).

### 6. Front end (Churn Portal)

`portal/` is a Streamlit app that uses the API over HTTP, in the style of a lightweight
operations portal:

- **Predict:** one customer → probability gauge, flag decision, risk band, campaign economics
  and *retention levers* (what-if offers such as a one-year contract or automatic payment,
  scored by the model).
- **Batch scoring:** upload CSV/XLSX → validation → scores, segment charts, CSV export, accuracy
  with an adjustable threshold when the real outcome is present, and a drift check of the batch.
- **Drift monitoring:** recent API traffic vs. the training data.
- **Model:** CV metrics, the ROI threshold and its economics, inputs, hyperparameters, limitations.
- **Drift simulator:** pick features, shift them (e.g. prices +20%, more month-to-month
  contracts) and see whether the detector catches it and how the model's decisions move.

Details and settings: [portal/README.md](portal/README.md).

### 7. Drift detection

`make train` saves a reference profile of the training inputs and predictions. Every batch the
API scores feeds a rolling window that is compared with it using PSI (and chi-square for
categories); results go to `GET /monitoring/drift`, to Prometheus (`churn_feature_psi`,
`churn_prediction_psi`, ...) with `FeatureDrift`, `PredictionDrift` and `DatasetDrift` alerts,
and to a "Data drift" row in Grafana. Batch files are checked with `make drift INPUT=...`, which
writes JSON and Markdown reports to `reports/drift/`. On simulated shifts of the holdout the
detector stays quiet on unchanged data and flags each shift on the right feature; details in
[docs/monitoring_plan.md](docs/monitoring_plan.md#drift-detection).

---

## Tests

```bash
make test   # or: uv run pytest
```

The suite covers the API (endpoints, validation), the feature transformers and encoders, the
experimentation runners, Optuna and MLflow helpers, threshold optimisation, production-model
loading and materialization, and the statistics helpers. `tests/test_schema.py` validates the
interim dataset with Pandera, so it needs `make data` first.

---

## CI/CD

`.github/workflows/ci.yml` runs on every pull request and on pushes to `main`:

| Job | What it does |
|---|---|
| **Lint** | `uv sync --locked`, then `ruff check` |
| **Tests** | `pytest` (the data-contract tests skip themselves when `data/interim` is absent) |
| **Docker image** | Builds the image, checks the app imports and the CLIs start; on `main`, pushes it to `ghcr.io/bemibrando/ml_telcocustomerchurn` tagged `sha-<commit>` and `latest` |

Dependencies are pinned in `uv.lock`; on Linux `torch` comes from the CPU-only index, which keeps
CI and the image small. After changing dependencies in `pyproject.toml`, run `uv lock` and commit
the lock file. To require green checks before merging, enable branch protection on `main` in the
GitHub repository settings.

The published image contains no model: mount `models/` (as `docker-compose.yml` does) or train
inside the stack.

---

## Troubleshooting

- **`run_id` not found in MLflow:** the `run_id` in `config/config.yaml` comes from another
  environment. Run `make experiments`.
- **Virtual environment not active:** `run_setup.py` and `run_inference.py` check for it. Use
  `uv run ...` (all `make` targets already do).
- **`UnicodeEncodeError` on Windows:** set `PYTHONIOENCODING=utf-8`
  (PowerShell: `$env:PYTHONIOENCODING='utf-8'`).

---

## Data

- **Dataset:** IBM Telco Customer Churn (`data/raw/Telco_customer_churn.xlsx`)
- **Size:** 7,043 customers; 20 model inputs (16 categorical + 4 numeric)

## Credits

The experimentation, serving and monitoring code was first developed in the FIAP POS MLE Tech
Challenge (phase 1) and has been ported to this repository and translated into English.
