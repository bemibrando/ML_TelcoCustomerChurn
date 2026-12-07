"""Shared Streamlit setup: page config, sidebar, API client and small display helpers."""

from __future__ import annotations

import os

import plotly.graph_objects as go
import streamlit as st

from portal.lib.client import ChurnApiClient, describe_error

API_BASE_URL = os.environ.get("PORTAL_API_BASE_URL", "http://localhost:8000")
# Address the browser can open (inside Docker the API is http://api:8000 for the portal only).
API_PUBLIC_URL = os.environ.get("PORTAL_API_PUBLIC_URL", API_BASE_URL)
GRAFANA_URL = os.environ.get("PORTAL_GRAFANA_URL", "http://localhost:3000")
# Campaign assumptions used in training (config/best_mlp_threshold_params.yaml → evaluation).
ACTIVATION_COST = float(os.environ.get("PORTAL_ACTIVATION_COST", "50"))
RETENTION_RATE = float(os.environ.get("PORTAL_RETENTION_RATE", "0.10"))

BAND_COLORS = {"Low": "#2e7d32", "Medium": "#f9a825", "High": "#ef6c00", "Very high": "#c62828"}
STATUS_STYLE = {
    "ok": ("OK", "#2e7d32"),
    "warning": ("Warning", "#f9a825"),
    "drift": ("Drift", "#c62828"),
    "insufficient_data": ("Not enough data", "#1565c0"),
}

PAGES = [
    ("pages/1_Predict.py", "Predict", ":material/person_search:",
     "Score one customer, see the risk band, campaign economics and which retention offers lower the risk."),
    ("pages/2_Batch_Scoring.py", "Batch scoring", ":material/upload_file:",
     "Upload a CSV/XLSX of customers, score them all, explore segments, check accuracy and drift."),
    ("pages/3_Drift_Monitoring.py", "Drift monitoring", ":material/monitoring:",
     "Compare recent API traffic with the training data (PSI per feature and for predictions)."),
    ("pages/4_Drift_Simulator.py", "Drift simulator", ":material/science:",
     "Pick features, shift them (prices up, more month-to-month, ...) and see whether drift is caught."),
]


def setup_page(title: str, icon: str = ":material/insights:") -> ChurnApiClient:
    st.set_page_config(page_title=f"{title} · Churn Portal", page_icon=icon, layout="wide")
    st.markdown(
        "<style>[data-testid='stAppDeployButton']{display:none} "
        "div[data-testid='stMetricValue']{font-size:1.6rem}</style>",
        unsafe_allow_html=True,
    )
    client = get_client()
    _sidebar(client)
    return client


@st.cache_resource
def get_client() -> ChurnApiClient:
    return ChurnApiClient(API_BASE_URL)


@st.cache_data(ttl=15, show_spinner=False)
def cached_health(base_url: str) -> dict | None:
    try:
        return get_client().health()
    except Exception:  # noqa: BLE001 - shown as "unreachable" in the sidebar
        return None


def _sidebar(client: ChurnApiClient) -> None:
    with st.sidebar:
        st.markdown("### Churn Portal")
        health = cached_health(client.base_url)
        if health:
            st.success(f"API online · {health['model']}", icon=":material/check_circle:")
            st.caption(f"Decision threshold **{health['threshold']:.2f}**")
        else:
            st.error("API unreachable", icon=":material/error:")
        st.caption(f"API: `{client.base_url}`")
        st.caption(f"Campaign: {ACTIVATION_COST:g} per contact · {RETENTION_RATE:.0%} retention")


def require_health(client: ChurnApiClient) -> dict:
    """Stop the page with a clear message when the API is down."""
    try:
        return client.health()
    except Exception as exc:  # noqa: BLE001
        st.error(
            f"{describe_error(exc)}\n\nStart the API with `make api` (or `make compose-full`) "
            f"and check `PORTAL_API_BASE_URL` (now `{client.base_url}`)."
        )
        st.stop()


def probability_gauge(probability: float, threshold: float) -> go.Figure:
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": "#37474f", "thickness": 0.3},
                "steps": [
                    {"range": [0, threshold * 100], "color": "#c8e6c9"},
                    {"range": [threshold * 100, 50], "color": "#fff3c4"},
                    {"range": [50, 75], "color": "#ffe0b2"},
                    {"range": [75, 100], "color": "#ffcdd2"},
                ],
                "threshold": {"line": {"color": "#c62828", "width": 3}, "value": threshold * 100},
            },
        )
    )
    figure.update_layout(height=230, margin={"t": 10, "b": 0, "l": 30, "r": 30})
    return figure


def status_badge(status: str) -> str:
    label, color = STATUS_STYLE.get(status, (status, "#616161"))
    return (
        f"<span style='background:{color};color:white;padding:0.25rem 0.7rem;"
        f"border-radius:0.4rem;font-weight:600'>{label}</span>"
    )
