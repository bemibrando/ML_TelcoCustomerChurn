# Batch Deployment Architecture - Churn Prediction

## Overview

This document describes the batch deployment architecture chosen for the telecom customer churn prediction model. The solution scores the whole customer base periodically (daily or weekly), so customers at risk of cancelling can be identified early and targeted by retention campaigns.

## Why a Batch Architecture

### Nature of the problem

We chose batch inference over real-time streaming because of these characteristics of the business problem:

1. **Churn is slow**: telecom churn is not an instant event. It is a gradual process of accumulated dissatisfaction, comparison with competitors and a considered decision over weeks or months.

2. **History matters**: the most predictive features depend on consolidated historical data:
   - **Tenure Months**: total time under contract (accumulated monthly)
   - **Total Charges**: total amount the customer has spent (historical sum)
   - **CLTV (Customer Lifetime Value)**: a metric computed from consumption history
   - **Consumption patterns**: services subscribed over time

3. **No real-time events needed**: churn prediction does not need an immediate reaction to events. Even if a customer has a bad experience today, it only shows up in churn risk after a while.

### Technical constraints of the MLP model

The Multilayer Perceptron (MLP) has characteristics that suit batch better:

1. **Aggregated features**: the MLP was trained on features that need temporal aggregation and non-trivial computation (such as CLTV and service engagement), which are not available in real time.

2. **Non-trivial preprocessing**: the feature pipeline includes:
   - ordinal encoding of categorical variables
   - normalisation/standardisation of numeric variables
   - derived features (e.g. `service_score`, `Support_Gap_Count`, `Price_Pressure_Ratio`)
   - geographic handling of cities (`GeoTransformer`)

3. **Batch efficiency**: neural networks are more efficient on batches, using vectorised CPU/GPU operations.

### Advantages of batch

| Advantage | Description |
|----------|-----------|
| **Simplicity** | Easier to build, test and maintain |
| **Lower cost** | No streaming infrastructure (Kafka, Flink, etc.) |
| **Scheduling** | Can run when compute is cheapest |
| **Consistency** | Every prediction in a run uses the same model version |
| **Auditability** | Easier to trace and reproduce results |
| **BI integration** | Results are easy to export to dashboards and CRM systems |

### Run frequency

- **Ideal**: daily (recommended for timely detection)
- **Acceptable**: weekly (about 7x less compute)

A daily run allows:
- faster detection of changes in risk profiles
- daily updates of the monitoring dashboards
- retention actions on the same day a customer is flagged

## Solution Architecture

### Component diagram

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Customer      │───▶│  Feature         │───▶│   MLP model     │
│   database      │    │  engineering     │    │   (PyTorch)     │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                      │
                                                      ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  CRM system     │◀───│  Results         │◀───│  Post-          │
│  / campaigns    │    │  (batch output)  │    │  processing     │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

### Main components

#### 1. Data pipeline (`src/data/`)

| Module | Responsibility |
|--------|------------------|
| `make_dataset.py` | Read the raw Excel file, drop duplicates/unused columns, fix `Total Charges`, save `data/interim/` |
| `clean_data.py` | Reusable cleaning helpers |
| `split_data.py` | Stratified train/validation/test split |

#### 2. Feature engineering (`src/features/`)

| Module | Responsibility |
|--------|------------------|
| `custom_transformers.py` | `FeatureEngineerTransformer` (business features) and `GeoTransformer` (geographic strategies) |
| `encoders.py` | Frequency, target, risk-band, ZIP-region and geo-cluster encoders |
| `build_features.py` | Legacy one-hot + scaling script for the first MLP baseline |

#### 3. Model (`src/models/`)

| Module | Responsibility |
|--------|------------------|
| `mlp.py` | PyTorch MLP architecture (input layer, hidden layer, 1-unit output) and training with early stopping |
| `train.py` | Production training from an experiment YAML; writes the artifact and updates `config.yaml` |
| `production.py` | Shared serving helpers: settings, input alignment, MLflow materialization, prediction with threshold |
| `predict_model.py` | Offline batch inference script |

**MLP architecture:**
```python
MLP(
  input_dim: number of features after engineering
  hidden_dim: tuned by Optuna (54 in the current model)
  output_dim: 1 (binary classification)
)
```

#### 4. Batch inference API (`src/api/`)

| Module | Responsibility |
|--------|------------------|
| `main.py` | FastAPI app with batch endpoints |
| `predictor.py` | Model loading and inference |
| `schemas.py` | Input/output validation with Pydantic |
| `metrics.py` | Custom Prometheus metrics |

**Endpoints:**
- `GET /health`: model health check
- `POST /predict`: batch inference (takes a list of customers, returns predictions)
- `GET /metrics`: Prometheus metrics

#### 5. Configuration (`config/`)

| File | Responsibility |
|---------|------------------|
| `config.yaml` | Main pipeline and production configuration |
| `best_params.yaml` | Best MLP hyperparameters and production threshold |
| `experiments/*.yaml` | Experiment, suite and Optuna configurations |

### Batch inference flow

```
1. Data collection
   └─▶ Load the full customer base

2. Preprocessing
   └─▶ Cleaning, missing-value handling, standardisation

3. Feature engineering
   └─▶ Apply the transformers (encoders, derived features)
   └─▶ Scale numeric features (StandardScaler)

4. Inference
   └─▶ Load the trained MLP pipeline
   └─▶ Run batch prediction
   └─▶ Get churn probabilities (0-1)

5. Post-processing
   └─▶ Apply the production threshold (config.yaml, currently 0.33-0.35)
   └─▶ Sort by descending probability
   └─▶ Pick the top N at-risk customers

6. Export
   └─▶ Save results to CSV/Parquet
   └─▶ Send them to the CRM/marketing system
   └─▶ Update the monitoring dashboard
```

## Deployment Infrastructure

### Containerisation (Docker)

The solution runs in Docker for reproducibility and portability:

```dockerfile
# Dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml src/ config/ models/ ./
RUN pip install -e .
EXPOSE 8000
ENTRYPOINT ["./entrypoint.sh"]
```

### Orchestration (Docker Compose)

```yaml
# docker-compose.yml
services:
  mlflow:      # experiment tracking
  train:       # production model materialization
  api:         # batch inference API
  prometheus:  # metrics collection
  grafana:     # dashboards
```

### Run scripts

| Script | Purpose |
|--------|------------|
| `run_setup.py` | Runs experiments, Optuna and model materialization |
| `run_train.py` | Trains the production model |
| `run_inference.py` | Runs batch inference |
| `entrypoint.sh` | Container entry point (`experiment`, `setup`, `optuna`, `train`, `inference`, `api`, `mlflow`) |

## Monitoring and Maintenance

### Monitoring metrics

The model is monitored with these metrics:

| Metric | Description | Target |
|---------|-----------|--------|
| **Recall** | Ability to catch churners | > 0.70 |
| **Precision** | Accuracy of positive predictions | > 0.60 |
| **F1-score** | Balance between recall and precision | > 0.65 |
| **AUC-ROC** | Overall discriminative power | > 0.80 |

See [monitoring_plan.md](monitoring_plan.md) for the API-level metrics and alerts.

### MLflow tracking

MLflow is used for:
- **Experiment tracking**: every training run is logged
- **Model registry**: versioning of production models (planned, see the roadmap)
- **Metric history**: performance over time

### Retraining

**Retraining triggers:**
1. **Calendar-based**: monthly or quarterly retraining
2. **Performance-based**: metrics fall below the threshold
3. **Data drift**: significant change in the data distribution

**Retraining pipeline:**
```bash
# Run the experiments + tuning and materialize the best model
make experiments

# Or retrain from the approved hyperparameters only
make train

# Check the model on the test set
make inference
```

## Cost Considerations

### Batch vs. streaming

| Aspect | Batch | Streaming |
|---------|-------|-----------|
| **Infrastructure** | Simple (standard CPU/GPU) | Complex (Kafka, Flink, etc.) |
| **Compute cost** | Low (runs on a schedule) | High (24/7) |
| **Latency** | Hours/days | Milliseconds |
| **Complexity** | Low | High |
| **Maintenance** | Simple | Complex |

### Cost estimate (daily batch)

- **Processing**: ~30 minutes on a standard CPU instance
- **Storage**: models + training data (~500MB)
- **Estimated monthly cost**: 10-20x lower than a streaming solution

## Conclusion

Batch deployment was chosen as the best fit for churn prediction, given:

1. **The nature of the problem**: a slow process that depends on history
2. **The model**: an MLP with aggregated features
3. **Business requirements**: scoring for retention campaigns
4. **Technical constraints**: simplicity, cost and maintainability

The solution is scalable, observable and ready for production, and can run daily to give the marketing and retention teams actionable insights.

---

**Related documentation:**
- [Model Card](model_card.md) - model details and metrics
- [ML Canvas](ml_canvas.html) - project overview
- [API collection](churn_api.postman_collection.json) - Postman collection
