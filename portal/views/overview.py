"""Overview: live status, the model at a glance, how the system fits together."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from portal.lib.ui import (  # noqa: E402
    cached_model_info,
    get_client,
    page_header,
    require_health,
    section,
)

client = get_client()
page_header(
    "Telco customer churn",
    "Customer Churn Portal",
    "Score customers for churn risk, decide who the retention campaign should contact, and check "
    "that today's customers still look like the ones the model learned from.",
)
health = require_health(client)
info = cached_model_info(client.base_url) or {}

try:
    drift = client.drift_status()
except Exception:  # noqa: BLE001
    drift = {}
report = drift.get("report") or {}
drift_value = {
    "ok": "Stable", "warning": "Warning", "drift": "Drift", "insufficient_data": "Too few records",
}.get(report.get("status"), "No check yet" if drift.get("enabled") else "Off")

status = st.columns(4)
status[0].metric("API", "Online" if health["status"] == "ok" else health["status"], border=True)
status[1].metric(
    "Model",
    health["model"].split()[0] + (f" v{health['model_version']}" if health.get("model_version") else ""),
    border=True,
    help=f"{health['model']}; registry version {health.get('model_version') or 'not registered'}.",
)
status[2].metric(
    "Threshold",
    f"{health['threshold']:.2f}",
    help="Customers at or above this churn probability are flagged for the retention campaign. "
    "Chosen to maximise campaign ROI, not fixed at 0.5.",
    border=True,
)
status[3].metric(
    "Drift",
    drift_value,
    help=f"Recent traffic vs. training data: {drift.get('window_records', 0):,} records in the API's window; "
    "checks run every 100.",
    border=True,
)

section("The model at a glance", "From the tuning and threshold runs that produced the served model.")
cv = (info.get("tuning") or {}).get("cv", {})
economics = (info.get("threshold_optimization") or {}).get("metrics", {})
glance = st.columns(4)
if cv:
    glance[0].metric("PR-AUC", f"{cv['pr_auc']['mean']:.3f}", f"± {cv['pr_auc']['std']:.3f} across folds",
                     delta_color="off", delta_arrow="off", border=True,
                     help="5-fold CV. Main selection metric; a random model scores the base churn rate, 0.265.")
    glance[1].metric("ROC-AUC", f"{cv['roc_auc']['mean']:.3f}", f"± {cv['roc_auc']['std']:.3f} across folds",
                     delta_color="off", delta_arrow="off", border=True, help="5-fold CV.")
if economics:
    contacted = (economics["tp"] + economics["fp"]) / sum(economics[k] for k in ("tp", "fp", "fn", "tn"))
    glance[2].metric("Recall", f"{economics['recall']:.0%}", f"{contacted:.0%} contacted",
                     delta_color="off", delta_arrow="off", border=True,
                     help="Churners caught, out-of-fold at the decision threshold.")
    glance[3].metric("ROI", f"{economics['roi']:.2f}", f"net {economics['iel']:,.0f}",
                     delta_color="off", delta_arrow="off", border=True,
                     help="Campaign ROI: (recovered value − lost value − contact cost) / contact cost.")

section("How the system fits together")


def flow(title: str, steps: list[tuple[str, str]], note: str) -> None:
    boxes = []
    for index, (name, detail) in enumerate(steps):
        if index:
            boxes.append("<div class='arrow'>→</div>")
        boxes.append(f"<div class='step'><b>{name}</b><span>{detail}</span></div>")
    st.markdown(
        f"<div class='flow'><div class='flow-title'>{title}</div><div class='flow-row'>{''.join(boxes)}</div>"
        f"<div class='flow-note'>{note}</div></div>",
        unsafe_allow_html=True,
    )


st.markdown(
    """<style>
    .flow {border:1px dashed #9fc7c2; border-radius:0.8rem; padding:0.9rem 1rem 0.6rem; margin-bottom:0.8rem}
    .flow-title {color:#0f766e; font-weight:600; letter-spacing:0.1em; font-size:0.75rem;
                 text-transform:uppercase; margin:0 0 0.6rem}
    .flow-row {display:flex; flex-wrap:wrap; align-items:stretch; gap:0.45rem}
    .flow .step {background:#ffffff; border:1px solid #dde4e2; border-radius:0.6rem; padding:0.55rem 0.8rem;
                 display:flex; flex-direction:column; min-width:8.5rem; flex:1}
    .flow .step b {color:#14213d; font-size:0.95rem}
    .flow .step span {color:#5b6577; font-size:0.8rem; line-height:1.3}
    .flow .arrow {align-self:center; color:#7a8b99; font-size:1.1rem}
    .flow-note {color:#5b6577; font-size:0.8rem; margin:0.5rem 0 0}
    </style>""",
    unsafe_allow_html=True,
)
flow(
    "Training · offline",
    [
        ("IBM Telco data", "7,043 customers"),
        ("Clean + split", "70 / 30, stratified"),
        ("Feature pipeline", "11 features · one-hot · SelectKBest"),
        ("Optuna", "50 trials, max PR-AUC"),
        ("ROI threshold", "out-of-fold search"),
        ("make train", "model + drift profile"),
    ],
    "Every run is tracked in MLflow (params, metrics, models). GitHub Actions lints, tests and "
    "builds the images on every pull request.",
)
flow(
    "Serving · online",
    [
        ("Streamlit portal", "this app, HTTP only"),
        ("FastAPI", "/predict · /model/info · /monitoring/drift"),
        ("Drift monitor", "PSI vs. training profile"),
        ("Prometheus", "metrics · drift alerts"),
        ("Grafana", "dashboards"),
    ],
    "The API loads the artifact written by make train (models/production/). Docker Compose runs "
    "the whole stack.",
)

section("Explore")
cards = [
    ("views/predict.py", "Predict", ":material/person_search:",
     "Score one customer: risk band, campaign economics and which retention offers lower the risk."),
    ("views/batch_scoring.py", "Batch scoring", ":material/upload_file:",
     "Upload customers, score them all, explore segments, check accuracy and drift."),
    ("views/drift_monitoring.py", "Drift monitoring", ":material/monitoring:",
     "Recent API traffic vs. the training data, feature by feature."),
    ("views/drift_simulator.py", "Drift simulator", ":material/science:",
     "Shift chosen features and see whether drift is caught and how decisions move."),
    ("views/model.py", "Model", ":material/neurology:",
     "Performance, decision threshold economics, inputs, hyperparameters and limitations."),
]
grid = st.columns(3)
for index, (path, title, icon, description) in enumerate(cards):
    with grid[index % 3].container(border=True, height="stretch"):
        st.page_link(path, label=title, icon=icon)
        st.caption(description)
