"""Churn Portal entry point: page setup, sidebar status and grouped navigation.

Run with `streamlit run portal/app.py`. The pages live in `portal/views/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from portal.lib.ui import (  # noqa: E402
    ACTIVATION_COST,
    API_PUBLIC_URL,
    GRAFANA_URL,
    RETENTION_RATE,
    cached_health,
    get_client,
)

st.set_page_config(page_title="Churn Portal", page_icon=":material/insights:", layout="wide")
st.markdown("<style>[data-testid='stAppDeployButton']{display:none}</style>", unsafe_allow_html=True)

VIEWS = Path(__file__).resolve().parent / "views"
PAGES = {
    "": [
        st.Page(VIEWS / "overview.py", title="Overview", icon=":material/space_dashboard:", url_path="overview", default=True),
    ],
    "Score": [
        st.Page(VIEWS / "predict.py", title="Predict", icon=":material/person_search:", url_path="predict"),
        st.Page(VIEWS / "batch_scoring.py", title="Batch scoring", icon=":material/upload_file:", url_path="batch"),
    ],
    "Monitor": [
        st.Page(VIEWS / "drift_monitoring.py", title="Drift monitoring", icon=":material/monitoring:", url_path="drift"),
        st.Page(VIEWS / "drift_simulator.py", title="Drift simulator", icon=":material/science:", url_path="simulator"),
    ],
    "About": [
        st.Page(VIEWS / "model.py", title="Model", icon=":material/neurology:", url_path="model"),
    ],
}

navigation = st.navigation(PAGES)

with st.sidebar:
    st.markdown("### :material/insights: Churn Portal")
    st.caption("Telco customer churn · MLOps demo")
    client = get_client()
    health = cached_health(client.base_url)
    if health:
        version = f" v{health['model_version']}" if health.get("model_version") else ""
        st.success(f"API online · {health['model']}{version}", icon=":material/check_circle:")
        st.caption(f"Decision threshold **{health['threshold']:.2f}**")
    else:
        st.error("API unreachable", icon=":material/error:")
    st.caption(f"Campaign: {ACTIVATION_COST:g} per contact · {RETENTION_RATE:.0%} retention")
    st.caption(f"[API docs]({API_PUBLIC_URL}/docs) · [Grafana]({GRAFANA_URL})")

navigation.run()
