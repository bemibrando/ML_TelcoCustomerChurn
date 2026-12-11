# Churn Portal (`portal/`)

A Streamlit front end for the [Churn Prediction API](../README.md#4-api). It talks to the API
**only over HTTP** (`httpx`): it never imports `src/` or loads the model, and it runs as its own
process or container.

## Run it

### Local

```bash
make api       # terminal 1: API at http://localhost:8000
make portal    # terminal 2: portal at http://localhost:8501
```

Windows without `make`: `python tasks.py api` and `python tasks.py portal` (after
`uv sync --extra portal`). The entry point is `portal/app.py`.

![Overview](../docs/images/portal_overview.jpg)

### Docker

```bash
make compose-build
make compose-portal   # api + portal
make compose-full     # mlflow + api + portal + prometheus + grafana
```

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PORTAL_API_BASE_URL` | `http://localhost:8000` | Where the portal calls the API (`http://api:8000` in Docker) |
| `PORTAL_API_PUBLIC_URL` | same as above | API address for links shown to the user |
| `PORTAL_GRAFANA_URL` | `http://localhost:3000` | Link to the Grafana dashboards |
| `PORTAL_ACTIVATION_COST` | `50` | Cost of one retention contact (campaign economics) |
| `PORTAL_RETENTION_RATE` | `0.10` | Share of contacted churners who stay |
| `PORTAL_API_ADMIN_TOKEN` | unset | Sent as `X-Admin-Token` when the API protects promote/rollback with `API_ADMIN_TOKEN` |

The last two match the assumptions used to choose the decision threshold
(`config/best_mlp_threshold_params.yaml` → `evaluation`).

## Pages

Grouped in the sidebar: **Overview**; **Score** (Predict, Batch scoring); **Monitor** (Drift
monitoring, Drift simulator); **About** (Model).

| Page | What it does |
|---|---|
| **Overview** | Live status (API, model, threshold, drift), the model at a glance (CV PR-AUC and ROC-AUC, recall at the threshold, campaign ROI), how the system fits together, links to every page |
| **Predict** | Fill in one customer (or paste a spreadsheet row) → churn probability gauge, flag/no-flag decision, risk band, campaign economics when CLTV is given, and **retention levers** |
| **Batch scoring** | Upload CSV/XLSX → column matching and per-cell validation → scoring in chunks → customer table with risk bands and CSV export, segment charts, **accuracy** with an adjustable threshold when the real outcome is included, and a **drift check** of the batch |
| **Drift monitoring** | The API's rolling window of recent traffic vs. the training data: status, PSI per feature and for predictions, the biggest change per feature, "recompute now" |
| **Model** | From `GET /model/info` and `GET /models`: a **Versions** tab (champion, challenger and previous, metrics side by side, promote with a confirmation, roll back), plus cross-validated metrics, the threshold decision with its confusion matrix and campaign economics (waterfall), inputs, engineered and excluded features, pipeline and hyperparameters, known limitations |
| **Drift simulator** | Pick features and shift them (numbers by % or a constant, categories by moving a share of customers to a value), or start from a preset scenario → drift status before/after, which shifts were caught, side effects, and how the share flagged for the campaign moves; optionally send the shifted batch to live monitoring |

### Retention levers

For a scored customer, the Predict page builds what-if variants that a retention team could
offer: a one- or two-year contract, automatic payment, tech support, online security, both, or a
10% discount. Each changes one thing; the model scores them and the page shows which offer moves
the risk most. This is how the **model** responds, not a measured causal effect: validate offers
with a controlled campaign.

![Retention levers](../docs/images/portal_retention_levers.jpg)

What-if variants are sent with `POST /predict?track=false`, so they do not enter drift monitoring.
Only the real customer does.

### Drift simulator

Shows what the drift detector would say if the customer base changed in a specific way.

1. Start from the 200-customer sample or an uploaded file.
2. Pick the features to shift, or a preset (price increase, newer customers, more
   month-to-month, fiber migration, more electronic checks, more senior citizens):
   - **numbers** (tenure, monthly/total charges): change by a % and/or add a constant;
   - **categories**: choose a target value and the share of the *other* customers moved to it.
3. **Run simulation**: both batches go to `POST /monitoring/drift/check`, and are scored with
   `track=false`, so nothing enters live monitoring. The page shows the status before → after,
   whether each chosen feature was detected, **side effects** (features that moved because of
   the shift, such as Total Charges after a price change, or add-on services after moving
   customers to "No internet service"), and the churn-probability distribution before and after.
4. Optionally **send the shifted batch to the API** as real traffic, to see it on the Drift
   monitoring page and in Grafana.

Shifted records stay valid API requests: values are clipped at 0, tenure stays an integer,
service fields follow Phone/Internet service, and Total Charges can be kept consistent with
tenure × monthly charges. The shift logic is in `lib/simulate.py`.

### Batch files

- Columns are matched by name ignoring case, spaces and underscores (`tenure_months` =
  `Tenure Months`). Files without a header can be named with the "column order" field.
- Required: the 19 model inputs (see the page's "Required columns" panel). Optional:
  `CustomerID`, `CLTV`, and the real outcome as `Churn Value` (0/1) or `Churn Label` (Yes/No).
- Blank `Total Charges` (brand-new customers in the IBM file) count as 0. Invalid cells are
  listed by row and column, and those rows are skipped.
- `portal/samples/customers_sample.csv` holds 200 held-out IBM customers with their outcome.
  The served model was refitted on all customers, so accuracy on this sample is **in-sample**;
  the page says so.

![Batch accuracy](../docs/images/portal_batch_accuracy.jpg)

## Code layout

| Path | Role |
|---|---|
| `app.py` | Entry point: page config, sidebar, grouped navigation (`st.navigation`) |
| `views/` | One file per page |
| `../.streamlit/config.toml` | Theme: palette, Inter and Space Grotesk, dark sidebar, chart colours |
| `lib/ui.py` | Settings, cached API client, page header, Plotly template, gauge and badges |
| `lib/client.py` | `ChurnApiClient` (health, predict, chunked batch, drift) and error messages |
| `lib/schema.py` | Field definitions, column matching, validation, service dependencies |
| `lib/insights.py` | Risk bands, retention levers, campaign economics, recall/precision, ROC-AUC, PR-AUC |
| `lib/simulate.py` | Numeric and categorical shifts for the drift simulator |

`lib/` does not import Streamlit, so it is unit-tested in CI (`tests/test_portal.py`); ROC-AUC and
PR-AUC are checked against scikit-learn.
