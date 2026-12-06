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

## Grafana Dashboards

The dashboard shipped in `monitoring/grafana/dashboards/churn_api.json` covers the overview panels.
The model and infrastructure dashboards below are planned.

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
