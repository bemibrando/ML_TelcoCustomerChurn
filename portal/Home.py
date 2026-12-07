"""Churn Portal: overview. A Streamlit client of the Churn Prediction API (HTTP only)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from portal.lib.client import describe_error  # noqa: E402
from portal.lib.ui import API_PUBLIC_URL, GRAFANA_URL, PAGES, setup_page, status_badge  # noqa: E402

client = setup_page("Overview", ":material/home:")

st.title("Customer Churn Portal")
st.caption(
    "Score telecom customers for churn risk, decide who to contact, and keep an eye on whether "
    "today's customers still look like the ones the model learned from."
)

try:
    health = client.health()
except Exception as exc:  # noqa: BLE001
    st.error(
        f"{describe_error(exc)}\n\nStart the API with `make api` (or `make compose-full`) and "
        f"check `PORTAL_API_BASE_URL` (now `{client.base_url}`)."
    )
    st.stop()

cols = st.columns(4)
cols[0].metric("API", "Online" if health["status"] == "ok" else health["status"])
cols[1].metric("Model", health["model"])
cols[2].metric(
    "Decision threshold",
    f"{health['threshold']:.2f}",
    help="Customers at or above this churn probability are flagged for the retention campaign. "
    "It was chosen to maximise campaign ROI, not fixed at 0.5.",
)

try:
    drift = client.drift_status()
except Exception:  # noqa: BLE001
    drift = None
report = (drift or {}).get("report")
if drift and not drift.get("enabled"):
    cols[3].metric("Drift monitoring", "Off", help="No reference profile: run `make train`.")
elif report:
    cols[3].markdown("**Drift (recent traffic)**")
    cols[3].markdown(status_badge(report["status"]), unsafe_allow_html=True)
else:
    cols[3].metric(
        "Drift (recent traffic)",
        "No check yet",
        help=f"{(drift or {}).get('window_records', 0)} records in the window; "
        "the first check runs after 100 scored customers.",
    )

st.divider()
st.subheader("What you can do here")
for path, title, icon, description in PAGES:
    link, text = st.columns([1, 3])
    link.page_link(path, label=title, icon=icon)
    text.caption(description)

st.divider()
with st.expander("How the model decides", icon=":material/info:"):
    st.markdown(
        f"""
- The model is an **MLP tuned with Optuna** on the IBM Telco dataset (7,043 customers). It uses
  contract, tenure, services, billing and demographics. It does **not** use IBM's own
  `Churn Score` (not available at prediction time) or `CLTV` (used only for economics).
- On held-out customers it ranks churners well (ROC-AUC ≈ 0.85, PR-AUC ≈ 0.67).
- At threshold **{health['threshold']:.2f}** it catches about 95% of churners while flagging about
  62% of customers: a wide, cheap campaign. Raise the threshold if contact capacity is limited.
- Known weak spots: lower recall for customers **with dependents** and on **two-year contracts**.
  See `docs/model_card.md`.
"""
    )
st.caption(f"Service dashboards: [Grafana]({GRAFANA_URL}) · API docs: [{API_PUBLIC_URL}/docs]({API_PUBLIC_URL}/docs)")
