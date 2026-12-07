"""Shared Streamlit pieces: settings, API client, page header, chart template, small widgets."""

from __future__ import annotations

import os

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from portal.lib.client import ChurnApiClient, describe_error

API_BASE_URL = os.environ.get("PORTAL_API_BASE_URL", "http://localhost:8000")
# Address the browser can open (inside Docker the API is http://api:8000 for the portal only).
API_PUBLIC_URL = os.environ.get("PORTAL_API_PUBLIC_URL", API_BASE_URL)
GRAFANA_URL = os.environ.get("PORTAL_GRAFANA_URL", "http://localhost:3000")
# Campaign assumptions used in training (config/best_mlp_threshold_params.yaml → evaluation).
ACTIVATION_COST = float(os.environ.get("PORTAL_ACTIVATION_COST", "50"))
RETENTION_RATE = float(os.environ.get("PORTAL_RETENTION_RATE", "0.10"))
# Sent as X-Admin-Token for promote/rollback when the API sets API_ADMIN_TOKEN.
ADMIN_TOKEN = os.environ.get("PORTAL_API_ADMIN_TOKEN")

# Palette (matches .streamlit/config.toml). Risk colours also differ in lightness.
INK = "#14213d"
MUTED = "#5b6577"
ACCENT = "#0f766e"
GRID = "#e6ebe9"
BAND_COLORS = {"Low": "#2e7d32", "Medium": "#e0a100", "High": "#e0702a", "Very high": "#b3261e"}
STATUS_COLORS = {"ok": "#2e7d32", "warning": "#e0a100", "drift": "#b3261e", "missing": "#7a8b99"}
STATUS_STYLE = {
    "ok": ("OK", "#2e7d32"),
    "warning": ("Warning", "#b07d00"),
    "drift": ("Drift", "#b3261e"),
    "insufficient_data": ("Not enough data", "#3b5b92"),
}

pio.templates["churn"] = go.layout.Template(
    layout=go.Layout(
        font={"family": "Inter, Arial, sans-serif", "size": 14, "color": INK},
        colorway=["#0f766e", "#ea8a2e", "#3b5b92", "#b84a62", "#7a8b99", "#c9a227"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"gridcolor": GRID, "zerolinecolor": GRID, "linecolor": GRID},
        yaxis={"gridcolor": GRID, "zerolinecolor": GRID, "linecolor": GRID},
        legend={"bgcolor": "rgba(0,0,0,0)"},
        hoverlabel={"font": {"family": "Inter, Arial, sans-serif"}},
        margin={"t": 30, "b": 10, "l": 10, "r": 10},
    )
)
pio.templates.default = "plotly_white+churn"


@st.cache_resource
def get_client() -> ChurnApiClient:
    return ChurnApiClient(API_BASE_URL, admin_token=ADMIN_TOKEN)


@st.cache_data(ttl=15, show_spinner=False)
def cached_health(base_url: str) -> dict | None:
    try:
        return get_client().health()
    except Exception:  # noqa: BLE001 - shown as "unreachable" in the sidebar
        return None


@st.cache_data(ttl=60, show_spinner=False)
def cached_model_info(base_url: str) -> dict | None:
    try:
        return get_client().model_info()
    except Exception:  # noqa: BLE001
        return None


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"<p style='color:{ACCENT};font-weight:600;letter-spacing:0.12em;font-size:0.8rem;"
        f"text-transform:uppercase;margin:0 0 -0.4rem 0'>{eyebrow}</p>",
        unsafe_allow_html=True,
    )
    st.title(title, anchor=False)
    st.markdown(f"<p style='color:{MUTED};font-size:1.05rem;max-width:58rem'>{subtitle}</p>",
                unsafe_allow_html=True)


def section(title: str, caption: str | None = None) -> None:
    st.subheader(title, anchor=False)
    if caption:
        st.caption(caption)


def require_health(client: ChurnApiClient) -> dict:
    """Stop the page with a clear message when the API is down."""
    try:
        return client.health()
    except Exception as exc:  # noqa: BLE001
        st.error(
            f"{describe_error(exc)}\n\nStart the API with `make api` (or `make compose-full`) "
            f"and check `PORTAL_API_BASE_URL` (now `{client.base_url}`).",
            icon=":material/cloud_off:",
        )
        st.stop()


def probability_gauge(probability: float, threshold: float) -> go.Figure:
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 44, "color": INK}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": MUTED},
                "bar": {"color": INK, "thickness": 0.28},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, threshold * 100], "color": "#d7eedd"},
                    {"range": [threshold * 100, 50], "color": "#fbeec2"},
                    {"range": [50, 75], "color": "#f8dcc4"},
                    {"range": [75, 100], "color": "#f2c9c5"},
                ],
                "threshold": {"line": {"color": "#b3261e", "width": 4}, "value": threshold * 100},
            },
        )
    )
    figure.update_layout(height=240, margin={"t": 20, "b": 0, "l": 30, "r": 30})
    return figure


def status_badge(status: str) -> str:
    label, color = STATUS_STYLE.get(status, (status, MUTED))
    return (
        f"<span style='background:{color};color:#fff;padding:0.2rem 0.75rem;"
        f"border-radius:999px;font-weight:600;font-size:0.95rem'>{label}</span>"
    )


def band_label(band: str) -> str:
    return f"<span style='color:{BAND_COLORS[band]};font-weight:700'>{band}</span>"
