"""Drift simulator: shift chosen features of a batch and check whether drift is detected."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from portal.lib.client import describe_error  # noqa: E402
from portal.lib.schema import (  # noqa: E402
    FIELD_BY_NAME,
    REQUIRED_COLUMNS,
    match_columns,
    read_table,
    to_records,
    validate_frame,
)
from portal.lib.simulate import CategoricalShift, NumericShift, apply_shifts, share_table  # noqa: E402
from portal.lib.ui import require_health, setup_page, status_badge  # noqa: E402

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "samples" / "customers_sample.csv"
STATUS_COLORS = {"ok": "#2e7d32", "warning": "#f9a825", "drift": "#c62828"}

# Ready-made scenarios: {feature: settings}. Numeric: (scale %, add). Categorical: (target, share %).
SCENARIOS: dict[str, dict[str, tuple]] = {
    "Custom": {},
    "Price increase: +20% monthly charges": {"Monthly Charges": (20, 0.0)},
    "Acquisition campaign: newer customers": {"Tenure Months": (-60, 0.0)},
    "Contract mix: 60% of others move to month-to-month": {"Contract": ("Month-to-month", 60)},
    "Fiber migration: half of the others move to fiber": {"Internet Service": ("Fiber optic", 50)},
    "Payment shift: 50% of others to electronic check": {"Payment Method": ("Electronic check", 50)},
    "Ageing base: 40% of others become senior citizens": {"Senior Citizen": ("Yes", 40)},
}

client = setup_page("Drift simulator", ":material/science:")
st.title("Drift simulator")
st.caption(
    "Choose features, shift them the way the customer base might change, and check whether the "
    "drift detector notices and how the model's decisions move. Nothing is added to live "
    "monitoring unless you send the batch at the end."
)
health = require_health(client)
threshold = float(health["threshold"])

# ---------------------------------------------------------------------------
# 1. Base batch
# ---------------------------------------------------------------------------
st.subheader("1. Base batch")
source = st.radio(
    "Customers to start from",
    ["Sample: 200 held-out customers", "Upload a file"],
    horizontal=True,
    label_visibility="collapsed",
)
if source.startswith("Sample"):
    name, data = SAMPLE_PATH.name, SAMPLE_PATH.read_bytes()
else:
    uploaded = st.file_uploader("Customers file (same format as Batch scoring)", type=["csv", "xlsx"])
    if uploaded is None:
        st.stop()
    name, data = uploaded.name, uploaded.getvalue()

try:
    table, missing = match_columns(read_table(name, data))
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not read `{name}`: {exc}")
    st.stop()
if missing:
    st.error("Missing required columns: " + ", ".join(f"`{c}`" for c in missing))
    st.stop()
checked = validate_frame(table)
base = checked.valid[list(REQUIRED_COLUMNS)].copy()
note = f" ({checked.n_invalid_rows} invalid rows skipped)" if checked.n_invalid_rows else ""
st.caption(f"**{name}**: {len(base):,} customers{note}. Drift checks need at least 100.")
if len(base) < 100:
    st.warning("Fewer than 100 valid customers: the check will report `insufficient_data`.")

# ---------------------------------------------------------------------------
# 2. Features and shifts
# ---------------------------------------------------------------------------
st.subheader("2. Features to shift")


def load_scenario() -> None:
    settings = SCENARIOS[st.session_state["scenario"]]
    st.session_state["features"] = list(settings)
    for feature, values in settings.items():
        if FIELD_BY_NAME[feature].kind == "number":
            st.session_state[f"pct_{feature}"], st.session_state[f"add_{feature}"] = values
        else:
            st.session_state[f"target_{feature}"], st.session_state[f"share_{feature}"] = values


st.selectbox("Start from a scenario (optional)", list(SCENARIOS), key="scenario", on_change=load_scenario)
features = st.multiselect(
    "Features",
    list(REQUIRED_COLUMNS),
    key="features",
    placeholder="Pick one or more features",
)

shifts = []
for feature in features:
    spec = FIELD_BY_NAME[feature]
    with st.container(border=True):
        label_col, first_col, second_col = st.columns([1.2, 2, 2])
        label_col.markdown(f"**{feature}**")
        if spec.kind == "number":
            st.session_state.setdefault(f"pct_{feature}", 20)
            st.session_state.setdefault(f"add_{feature}", 0.0)
            pct = first_col.slider("Change (%)", -90, 200, step=5, key=f"pct_{feature}")
            add = second_col.number_input("Then add", step=1.0, key=f"add_{feature}",
                                          help="Added after the % change, e.g. +10 monthly charges.")
            shifts.append(NumericShift(feature, scale_pct=pct, add=add))
        else:
            st.session_state.setdefault(f"target_{feature}", spec.options[-1])
            st.session_state.setdefault(f"share_{feature}", 50)
            target = first_col.selectbox("Move customers to", spec.options, key=f"target_{feature}")
            share = second_col.slider("Share of the others moved (%)", 0, 100, step=5, key=f"share_{feature}",
                                      help=f"Of the customers not already '{target}', this share is switched to it.")
            shifts.append(CategoricalShift(feature, target, share / 100))

options_col, seed_col = st.columns([3, 1])
keep_total = options_col.checkbox(
    "Keep Total Charges consistent with tenure × monthly charges",
    value=True,
    help="Real bills move together: if prices or tenure change, so does the total billed.",
)
seed = seed_col.number_input("Random seed", min_value=0, value=7, step=1)

if not shifts:
    st.info("Pick at least one feature (or a scenario) to shift.", icon=":material/arrow_upward:")
    st.stop()

if st.button("Run simulation", type="primary", icon=":material/science:"):
    shifted = apply_shifts(base, shifts, seed=int(seed), keep_total_consistent=keep_total)
    with st.spinner("Scoring both batches and checking drift…"):
        try:
            before_records, after_records = to_records(base), to_records(shifted)
            result = {
                "base": base,
                "shifted": shifted,
                "shifts": shifts,
                "drift_before": client.drift_check(before_records)["report"],
                "drift_after": client.drift_check(after_records)["report"],
                "p_before": [p["churn_probability"] for p in client.predict_many(before_records, track=False)["predictions"]],
                "p_after": [p["churn_probability"] for p in client.predict_many(after_records, track=False)["predictions"]],
            }
        except Exception as exc:  # noqa: BLE001
            st.error(describe_error(exc))
            st.stop()
    st.session_state["simulation"] = result

result = st.session_state.get("simulation")
if not result:
    st.stop()
if result["shifts"] != shifts:
    st.warning("The settings changed since the last run. Click **Run simulation** to update.")

before, after = result["drift_before"], result["drift_after"]
if before is None or after is None:
    st.info("Drift monitoring is off on the API (no reference profile; run `make train`).")
    st.stop()

# ---------------------------------------------------------------------------
# 3. Results
# ---------------------------------------------------------------------------
st.divider()
st.subheader("3. Did the detector catch it?")
p_before = pd.Series(result["p_before"])
p_after = pd.Series(result["p_after"])

cols = st.columns(4)
cols[0].markdown("**Status: before → after**")
cols[0].markdown(f"{status_badge(before['status'])} → {status_badge(after['status'])}", unsafe_allow_html=True)
cols[1].metric("Drifted features", f"{len(after['drifted_features'])}",
               help=", ".join(after["drifted_features"]) or "None")
cols[2].metric(
    "Prediction PSI",
    f"{(after.get('prediction') or {}).get('psi', float('nan')):.3f}",
    help="≥ 0.25 means the model's output distribution itself moved (retraining signal).",
)
flag_before, flag_after = (p_before >= threshold).mean(), (p_after >= threshold).mean()
cols[3].metric("Flagged for campaign", f"{flag_after:.0%}", f"{(flag_after - flag_before) * 100:+.1f} pts vs. before",
               delta_color="off")
if after["dataset_drift"]:
    st.error("**Retraining signal raised** for the shifted batch.", icon=":material/warning:")

chosen = {s.feature for s in result["shifts"]}
rows = []
for feature, report in after["features"].items():
    if report.get("psi") is None:
        continue
    rows.append({
        "feature": feature,
        "shifted by you": "Yes" if feature in chosen else "",
        "PSI before": before["features"][feature]["psi"],
        "PSI after": report["psi"],
        "status": report["status"],
        "detected": "✔" if feature in chosen and report["status"] != "ok" else (
            "✘ missed" if feature in chosen else ("side effect" if report["status"] != "ok" else "")),
    })
table = pd.DataFrame(rows).sort_values("PSI after", ascending=False)

chart_col, table_col = st.columns([3, 2], gap="large")
plot = table.sort_values("PSI after").assign(
    label=lambda d: d["feature"] + d["shifted by you"].map({"Yes": "  ★", "": ""})
)
chart = px.bar(plot, x="PSI after", y="label", orientation="h", color="status",
               color_discrete_map=STATUS_COLORS)
chart.add_vline(x=0.1, line_dash="dot", line_color="#f9a825", annotation_text="0.1")
chart.add_vline(x=0.25, line_dash="dot", line_color="#c62828", annotation_text="0.25")
chart.update_layout(height=520, yaxis_title=None, xaxis_title="PSI vs. training data (★ = shifted by you)",
                    showlegend=False, margin={"t": 30})
chart_col.plotly_chart(chart, width="stretch")
table_col.dataframe(
    table,
    hide_index=True,
    width="stretch",
    height=520,
    column_config={
        "PSI before": st.column_config.NumberColumn(format="%.3f"),
        "PSI after": st.column_config.NumberColumn(format="%.3f"),
    },
)
st.caption(
    "**Side effect** = a feature you did not pick that moved anyway, e.g. Total Charges when prices "
    "change, or add-on services when customers move to/from 'No internet service'. "
    "A small shift (PSI < 0.1) is treated as normal variation."
)

st.subheader("How the model's decisions move")
hist = px.histogram(
    pd.DataFrame({"probability": pd.concat([p_before, p_after]),
                  "batch": ["before"] * len(p_before) + ["after"] * len(p_after)}),
    x="probability", color="batch", barmode="overlay", nbins=30, opacity=0.6,
    color_discrete_map={"before": "#90a4ae", "after": "#c62828"},
)
hist.add_vline(x=threshold, line_color="#37474f", annotation_text="threshold")
hist.update_layout(height=300, xaxis_tickformat=".0%", xaxis_title="Churn probability",
                   yaxis_title="Customers", margin={"t": 30})
st.plotly_chart(hist, width="stretch")
st.caption(f"Average probability {p_before.mean():.1%} → {p_after.mean():.1%}; "
           f"flagged {flag_before:.0%} → {flag_after:.0%}.")

with st.expander("Before vs. after for each shifted feature", icon=":material/compare_arrows:"):
    for shift in result["shifts"]:
        st.markdown(f"**{shift.describe()}**")
        st.dataframe(share_table(result["base"], result["shifted"], shift.feature), width="stretch")

st.subheader("4. Send to live monitoring (optional)")
st.caption(
    "Scores the shifted batch as real traffic, so it shows up on the Drift monitoring page and "
    "in Grafana. The API keeps the latest 1,000 records, so real traffic pushes it out over time."
)
if st.button(f"Send {len(result['shifted']):,} shifted customers to the API", icon=":material/send:"):
    try:
        client.predict_many(to_records(result["shifted"]), track=True)
        client.drift_status(refresh=True)
    except Exception as exc:  # noqa: BLE001
        st.error(describe_error(exc))
    else:
        st.success("Sent. Open the Drift monitoring page to see the live window.", icon=":material/check:")
        st.page_link("pages/3_Drift_Monitoring.py", label="Drift monitoring", icon=":material/monitoring:")
