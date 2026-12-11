# Monitoring Plan - Churn Prediction API

## Overview

This document describes the monitoring plan for the churn prediction API: metrics, alerts and incident-response procedures.

## Monitoring Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   API       │────▶│  Prometheus │────▶│   Grafana   │
│  FastAPI    │     │   :9090     │     │   :3000     │
└─────────────┘     └─────────────┘     └─────────────┘
       │                    │                    │
       │                    ▼                    │
       │            ┌─────────────┐              │
       │            │   Alerts    │──────────────┘
       │            │  (Alertmgr) │
       ▼            └─────────────┘
┌─────────────┐
│   MLflow    │
│   :5000     │
└─────────────┘
```

## Collected Metrics

### 1. Business / ML metrics

| Metric | Type | Description | Labels |
|---------|------|-----------|--------|
| `churn_predictions_total` | Counter | Total predictions served | `model` |
| `churn_probability` | Histogram | Distribution of churn probabilities | - |
| `churn_prediction_confidence` | Gauge | Average confidence of the latest predictions | `model` |

### 2. Performance metrics

| Metric | Type | Description | Labels |
|---------|------|-----------|--------|
| `churn_api_request_latency_seconds` | Histogram | API request latency | `endpoint` |
| `churn_prediction_latency_seconds` | Histogram | Model prediction time | `model` |

### 3. Error metrics

| Metric | Type | Description | Labels |
|---------|------|-----------|--------|
| `churn_api_requests_total` | Counter | Total requests | `endpoint`, `method`, `status` |
| `churn_api_request_errors_total` | Counter | Total API errors | `endpoint`, `error_type` |
| `churn_prediction_errors_total` | Counter | Errors during prediction | `model`, `error_type` |

### 4. Model health metrics

| Metric | Type | Description | Labels |
|---------|------|-----------|--------|
| `churn_model_loaded` | Gauge | Model loaded (1) or not (0) | `model_name` |
| `churn_model_load_time_seconds` | Gauge | Model load time | `model_name` |

### 5. Drift metrics

Computed by the API on a rolling window of the latest scored records (`window_size`, default
1,000), recomputed every `check_every` records (default 100). See [Drift detection](#drift-detection).

| Metric | Type | Description | Labels |
|---------|------|-----------|--------|
| `churn_feature_psi` | Gauge | PSI of each input feature vs. the training reference | `feature` |
| `churn_prediction_psi` | Gauge | PSI of the predicted probabilities vs. the training reference | - |
| `churn_drift_share` | Gauge | Share of features with PSI ≥ 0.25 | - |
| `churn_dataset_drift` | Gauge | 1 when the retraining signal is raised | - |
| `churn_drift_status` | Gauge | -1 insufficient data, 0 ok, 1 warning, 2 drift | - |
| `churn_drift_window_records` | Gauge | Records in the window used by the latest check | - |
| `churn_drift_checks_total` | Counter | Drift checks run, by resulting status | `status` |

## Configured Alerts

The rules live in `monitoring/alerts.yml`.

### Critical alerts (severity: critical)

| Alert | Condition | Duration | Action |
|--------|----------|---------|------|
| `APIDown` | API not responding | 1 min | Page the team immediately |
| `APIHealthyButModelDown` | API up, model unavailable | 2 min | Check model loading |
| `ScrapeTargetsDown` | Services not responding to Prometheus | 2 min | Check the infrastructure |

### High alerts (severity: high)

| Alert | Condition | Duration | Action |
|--------|----------|---------|------|
| `HighErrorRate` | Error rate > 5% | 2 min | Investigate error logs |
| `ModelNotLoaded` | Model not loaded | 1 min | Reload the model |
| `PredictionErrors` | Errors during prediction | 2 min | Check the input data |
| `GrafanaDown` | Grafana unavailable | 2 min | Restart the service |
| `MLflowDown` | MLflow unavailable | 3 min | Check MLflow |

### Medium alerts (severity: medium)

| Alert | Condition | Duration | Action |
|--------|----------|---------|------|
| `HighLatency` | p95 latency > 1s | 5 min | Optimise queries/model |
| `HighPredictionLatency` | p95 prediction latency > 500ms | 5 min | Optimise inference |

### Warning alerts (severity: warning)

| Alert | Condition | Duration | Action |
|--------|----------|---------|------|
| `LowPredictionConfidence` | Average confidence < 30% | 10 min | Assess model quality |
| `HighPredictionVolume` | Volume > 10 predictions/second | 5 min | Plan scaling |
| `SlowModelLoad` | Load time > 30s | 1 min | Optimise loading |
| `PrometheusRestart` | Prometheus restarted | 1 min | Check stability |

## Incident-Response Playbook

### 1. API down (APIDown)

**Symptoms:**
- The `/health` endpoint does not respond
- `APIDown` alert fired

**Actions:**
1. Check the container status: `docker compose ps`
2. Check the logs: `docker compose logs api`
3. Restart the service: `docker compose restart api`
4. If it persists, check:
   - Memory/CPU usage
   - Disk space
   - Connectivity to dependent services (MLflow)

### 2. Model not loaded (ModelNotLoaded / APIHealthyButModelDown)

**Symptoms:**
- The API responds but does not predict
- Metric `churn_model_loaded` = 0

**Actions:**
1. Check the load logs: `docker compose logs api | grep "loaded"`
2. Check that the model file exists
3. Check the model URI in MLflow
4. Reload the model by restarting the API
5. If it persists, check:
   - Model version compatibility
   - MLflow dependencies

### 3. High error rate (HighErrorRate)

**Symptoms:**
- Error rate > 5%
- `HighErrorRate` alert fired

**Actions:**
1. Identify the error type: `churn_api_request_errors_total`
2. Check the error logs: `docker compose logs api | grep ERROR`
3. Look for patterns:
   - Data validation errors?
   - Timeouts?
   - Model errors?
4. Corrective actions:
   - Fix the validation schema
   - Raise the timeout
   - Update the model

### 4. High latency (HighLatency / HighPredictionLatency)

**Symptoms:**
- p95 latency > 1s (API) or > 500ms (prediction)
- Matching alerts fired

**Actions:**
1. Check latency metrics per endpoint
2. Analyse the logs of slow requests
3. Check:
   - CPU/memory usage
   - Prediction batch size
   - Model complexity
4. Possible optimisations:
   - Smaller batches
   - A lighter model
   - Caching

### 5. Low prediction confidence (LowPredictionConfidence)

**Symptoms:**
- Average confidence < 30%
- `LowPredictionConfidence` alert fired

**Actions:**
1. Analyse the probability distribution
2. Check whether the input data is in the expected domain
3. Decide whether to:
   - Retrain the model
   - Adjust the threshold
   - Collect more data

### 6. Prediction errors (PredictionErrors)

**Symptoms:**
- Errors while running predictions
- `PredictionErrors` alert fired

**Actions:**
1. Identify the error type (`error_type` label)
2. Check the input data:
   - Null values?
   - Wrong types?
   - Missing features?
3. Validate the input schema
4. If the error persists, consider:
   - Updating the preprocessing
   - Retraining the model with more data

## Drift detection

The IBM data is a single snapshot, so drift is measured against a **reference profile** of the
training data, saved by `make train` to `models/production/mlp_optuna/reference_profile.json`.
It holds, for each of the 19 API input columns, the decile bins (numeric) or category shares
(categorical), plus the distribution of the model's probabilities. Code: `src/monitoring/`.

### Statistics

- **PSI (population stability index)** per feature and for the predicted probabilities.
  `< 0.1` stable, `0.1–0.25` moderate shift (`warning`), `≥ 0.25` drift.
  Categories never seen in training go to an `__unseen__` bucket and are reported as a share.
- **Chi-square** goodness-of-fit for categorical columns, reported as supporting evidence. With
  large batches it flags tiny shifts, so PSI drives the status.

### Status of a check

| Status | Meaning |
|---|---|
| `ok` | Every feature and the predictions are stable |
| `warning` | Something is in the moderate band (PSI ≥ 0.1), nothing drifts |
| `drift` | At least one feature, or the predictions, has PSI ≥ 0.25 |
| `insufficient_data` | Fewer than 100 rows; statistics are reported but too noisy to act on |

`dataset_drift` is the stronger **retraining signal**: ≥ 30% of features drift, or the
prediction distribution drifts. All thresholds live in `config/config.yaml` under
`monitoring.drift`.

### Where it runs

| Where | How | Output |
|---|---|---|
| API (online) | Every `/predict` feeds the rolling window | Prometheus gauges, `GET /monitoring/drift` (`?refresh=true` to recompute now) |
| Batch | `make drift INPUT=path/to/batch.csv` (`--fail-on-drift` exits 1 on drift) | `reports/drift/drift_<timestamp>.json` and `.md` |

### Alerts

| Alert | Condition | Severity |
|---|---|---|
| `FeatureDrift` | max feature PSI ≥ 0.25 for 15 min | warning |
| `PredictionDrift` | prediction PSI ≥ 0.25 for 15 min | high |
| `DatasetDrift` | `churn_dataset_drift == 1` for 30 min | high |

The first two ignore checks with insufficient data.

### Validation on simulated drift

`make drift-simulate` applies known shifts to the 30% holdout customers
(`scripts/simulate_drift.py`; reports in `reports/drift/simulation/`):

| Scenario | Status | Dataset drift | Drifted features | Max feature PSI | Prediction PSI | Flagged @ 0.21 |
|---|---|---|---|---:|---:|---:|
| No shift | ok | no | — | 0.006 | 0.004 | 62% |
| Acquisition campaign (new customers 6x) | drift | no | Tenure Months, Total Charges | 0.756 | 0.232 | 80% |
| Prices +20% | drift | no | Monthly Charges | 1.023 | 0.002 | 62% |
| Half of DSL moved to fiber | warning | no | — (Internet Service 0.171) | 0.171 | 0.010 | 65% |
| Month-to-month becomes ~85% | drift | **yes** | Tenure Months, Contract | 0.799 | 0.444 | 86% |
| 50 customers only | insufficient_data | no | (Total Charges, noise) | 0.267 | 0.207 | 64% |

The unchanged batch stays quiet, each shift is flagged on the right feature, and only the
contract shift moves the predictions enough to raise the retraining signal. A price rise
drifts an input without changing predictions much: worth knowing, not necessarily a reason to
retrain. The same scenarios sent through the running API (Docker stack) gave the same statuses,
and Prometheus moved all three drift alerts to `pending`.

The Churn Portal's **Drift simulator** page does the same interactively: pick the features
and the size of the shift, compare the status before and after, and optionally send the
shifted batch to the API as live traffic (see `portal/README.md`).

![Grafana drift panels after the contract-mix scenario](images/grafana_drift_panels.jpg)

### Playbook: drift alert

1. Open `GET /monitoring/drift` (or the Grafana drift row) to see which features moved.
2. Check upstream first: a schema or encoding change (e.g. a new category in `__unseen__`) is a
   data-quality bug, not drift.
3. Confirm on a full batch: `make drift INPUT=<latest batch>`.
4. If the shift is real and `dataset_drift` is raised, evaluate the current model on recent
   labelled data and retrain if it degraded (phase 13 of the roadmap).

### Limitations

- Drift is not performance: real churn labels arrive months later, so concept drift (the
  relationship between inputs and churn changing) is not measured yet.
- The prediction reference uses in-sample probabilities from the training data, which are
  slightly sharper than live scores; small prediction PSI values are expected.
- The API window is per process and in memory; it resets on restart and is not shared across
  replicas. Batch checks are the source of record.

## Grafana Dashboards

The dashboard shipped in `monitoring/grafana/dashboards/churn_api.json` covers the overview panels
and a **Data drift** row (status, prediction PSI, share of drifted features, records in the
window, feature PSI now and over time). The model and infrastructure dashboards below are planned.

### Main dashboard - Overview

**Panels:**
1. **API status** - overall health (up/down)
2. **Requests per second** - traffic volume
3. **Error rate** - error percentage
4. **Latency (p50, p95, p99)** - API performance
5. **Predictions served** - cumulative total
6. **Average confidence** - prediction quality

### ML model dashboard

**Panels:**
1. **Model status** - loaded / not loaded
2. **Load time** - load performance
3. **Prediction latency** - inference time
4. **Probability distribution** - churn histogram
5. **Errors by type** - error breakdown

### Infrastructure dashboard

**Panels:**
1. **Service status** - every container
2. **Resource usage** - CPU/memory
3. **Availability** - service uptime

## Maintenance Procedures

### Daily
- [ ] Check the Grafana dashboards
- [ ] Check pending alerts
- [ ] Review critical error logs

### Weekly
- [ ] Analyse latency trends
- [ ] Review prediction volume
- [ ] Assess prediction quality (confidence)

### Monthly
- [ ] Review alert thresholds
- [ ] Assess the need for retraining
- [ ] Plan performance improvements

## Escalation

| Role | Owner | Channel |
|--------|-------------|---------|
| Primary on-call | ML Engineering | to be defined |
| Secondary on-call | DevOps | to be defined |
| Tech lead | Engineering | to be defined |

## References

- [Prometheus documentation](https://prometheus.io/docs/)
- [Grafana documentation](https://grafana.com/docs/)
