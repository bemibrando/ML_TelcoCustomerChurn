"""Predict: score one customer, explain the decision with what-if retention levers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from portal.lib.client import describe_error  # noqa: E402
from portal.lib.insights import campaign_value, retention_levers, risk_band  # noqa: E402
from portal.lib.schema import (  # noqa: E402
    FIELDS,
    INTERNET_SERVICES,
    NO_INTERNET,
    NO_PHONE,
    REQUIRED_COLUMNS,
    enforce_dependencies,
    parse_row,
)
from portal.lib.ui import (  # noqa: E402
    ACTIVATION_COST,
    BAND_COLORS,
    RETENTION_RATE,
    probability_gauge,
    require_health,
    setup_page,
)

client = setup_page("Predict", ":material/person_search:")
st.title("Predict churn for one customer")
st.caption(
    "Fill in the customer, score it, and see which retention offers would lower the predicted risk."
)
health = require_health(client)
threshold = float(health["threshold"])

for spec in FIELDS:
    st.session_state.setdefault(f"in_{spec.name}", spec.default)
st.session_state.setdefault("auto_total", True)
st.session_state.setdefault("in_CLTV", 4400.0)

with st.expander("Paste a whole row (from a spreadsheet or CSV)", icon=":material/content_paste:"):
    order = st.text_input("Column names, comma-separated", value=", ".join(REQUIRED_COLUMNS))
    values = st.text_input("Values, in the same order", placeholder="Female, No, Yes, No, 12, ...")
    if st.button("Apply values", icon=":material/check:"):
        try:
            parsed = parse_row(order, values)
        except ValueError as exc:
            st.error(str(exc))
        else:
            for name, value in parsed.items():
                st.session_state[f"in_{name}"] = value
            if "Total Charges" in parsed:
                st.session_state["auto_total"] = False
            missing = sorted(set(REQUIRED_COLUMNS) - set(parsed))
            if missing:
                st.session_state["paste_note"] = f"Kept current values for: {', '.join(missing)}"
            st.rerun()
    if note := st.session_state.pop("paste_note", None):
        st.info(note)

phone_off = st.session_state["in_Phone Service"] == "No"
internet_off = st.session_state["in_Internet Service"] == "No"


def field_input(container, name: str) -> None:
    spec = next(f for f in FIELDS if f.name == name)
    key = f"in_{name}"
    disabled = (name == "Multiple Lines" and phone_off) or (name in INTERNET_SERVICES and internet_off)
    if disabled:
        st.session_state[key] = NO_PHONE if name == "Multiple Lines" else NO_INTERNET
    elif st.session_state[key] in (NO_PHONE, NO_INTERNET):
        st.session_state[key] = "No"
    if spec.kind == "category":
        container.selectbox(name, spec.options, key=key, help=spec.help or None, disabled=disabled)
    elif name == "Total Charges":
        auto = st.session_state["auto_total"]
        if auto:
            st.session_state[key] = round(
                float(st.session_state["in_Tenure Months"]) * float(st.session_state["in_Monthly Charges"]), 2
            )
        container.number_input(name, min_value=0.0, step=10.0, key=key, help=spec.help, disabled=auto)
        container.checkbox("Estimate as tenure × monthly charges", key="auto_total")
    elif name == "Tenure Months":
        container.number_input(name, min_value=0, max_value=120, step=1, key=key, help=spec.help)
    else:
        container.number_input(name, min_value=0.0, step=1.0, key=key, help=spec.help)


profile_col, account_col, services_col = st.columns(3, gap="large")
with profile_col:
    st.markdown("##### Profile")
    for name in ("Gender", "Senior Citizen", "Partner", "Dependents"):
        field_input(profile_col, name)
    st.markdown("##### Value (optional)")
    profile_col.number_input(
        "CLTV",
        min_value=0.0,
        step=100.0,
        key="in_CLTV",
        help="Customer lifetime value. Not used by the model; used to estimate campaign economics.",
    )
with account_col:
    st.markdown("##### Account")
    for name in ("Tenure Months", "Contract", "Paperless Billing", "Payment Method", "Monthly Charges", "Total Charges"):
        field_input(account_col, name)
with services_col:
    st.markdown("##### Services")
    for name in ("Phone Service", "Multiple Lines", "Internet Service", *INTERNET_SERVICES):
        field_input(services_col, name)

customer = enforce_dependencies({name: st.session_state[f"in_{name}"] for name in REQUIRED_COLUMNS})
customer["Tenure Months"] = int(customer["Tenure Months"])
cltv = float(st.session_state["in_CLTV"]) or None

if st.button("Predict churn risk", type="primary", icon=":material/bolt:", use_container_width=True):
    levers = retention_levers(customer)
    try:
        scored = client.predict([customer])
        # What-if variants are not real customers: keep them out of drift monitoring.
        what_if = client.predict([lever.record for lever in levers], track=False) if levers else {"predictions": []}
    except Exception as exc:  # noqa: BLE001
        st.error(describe_error(exc))
    else:
        st.session_state["result"] = {
            "customer": customer,
            "cltv": cltv,
            "probability": scored["predictions"][0]["churn_probability"],
            "levers": [
                (lever, prediction["churn_probability"])
                for lever, prediction in zip(levers, what_if["predictions"])
            ],
        }

result = st.session_state.get("result")
if not result:
    st.stop()
if result["customer"] != customer or result["cltv"] != cltv:
    st.warning("The inputs changed since this prediction. Click **Predict churn risk** to update it.")

probability = result["probability"]
band = risk_band(probability, threshold)
flagged = probability >= threshold

st.divider()
gauge_col, verdict_col = st.columns([2, 3], gap="large")
with gauge_col:
    st.plotly_chart(probability_gauge(probability, threshold), use_container_width=True)
    st.caption(f"Red line: decision threshold ({threshold:.0%}).")
with verdict_col:
    if flagged:
        st.error("**Flag for the retention campaign**: likely to churn.", icon=":material/campaign:")
    else:
        st.success("**No action needed**: below the decision threshold.", icon=":material/verified:")
    band_cols = st.columns(2)
    band_cols[0].markdown(
        f"**Risk band**<br><span style='font-size:1.6rem;color:{BAND_COLORS[band]};font-weight:700'>"
        f"{band}</span>",
        unsafe_allow_html=True,
    )
    band_cols[1].metric("Churn probability", f"{probability:.1%}")
    economics = campaign_value(
        probability, result["cltv"], activation_cost=ACTIVATION_COST, retention_rate=RETENTION_RATE
    )
    if economics:
        econ = st.columns(3)
        econ[0].metric("Value at risk", f"{economics['value_at_risk']:,.0f}", help="Probability × CLTV.")
        econ[1].metric(
            "Recovered",
            f"{economics['expected_recovered']:,.0f}",
            help=f"Expected value recovered: value at risk × {RETENTION_RATE:.0%} retention rate.",
        )
        econ[2].metric(
            "Net",
            f"{economics['net']:,.0f}",
            delta="worth a contact" if economics["net"] > 0 else "below contact cost",
            delta_color="normal" if economics["net"] > 0 else "inverse",
            help=f"Recovered − {ACTIVATION_COST:g} contact cost.",
        )

st.subheader("Retention levers")
if not result["levers"]:
    st.info("No standard offers apply to this customer (already on a long contract with automatic payment and support).")
else:
    levers = pd.DataFrame(
        [
            {
                "Offer": lever.name,
                "Change": lever.description,
                "New probability": p,
                "Change in risk (pts)": (p - probability) * 100,
                "Still flagged": "Yes" if p >= threshold else "No",
            }
            for lever, p in result["levers"]
        ]
    ).sort_values("New probability")
    chart = px.bar(
        levers.iloc[::-1],  # plotly draws the first row at the bottom: best offer on top
        x="New probability",
        y="Offer",
        orientation="h",
        text=levers["New probability"].iloc[::-1].map(lambda v: f"{v:.0%}"),
        color="Change in risk (pts)",
        color_continuous_scale=["#2e7d32", "#cfd8dc", "#c62828"],
        color_continuous_midpoint=0,
    )
    chart.add_vline(x=probability, line_dash="dot", line_color="#37474f",
                    annotation_text="current", annotation_position="top")
    chart.add_vline(x=threshold, line_color="#c62828", annotation_text="threshold",
                    annotation_position="top")
    chart.update_layout(height=60 + 45 * len(levers), margin={"t": 30, "b": 10},
                        xaxis_tickformat=".0%", yaxis_title=None, coloraxis_showscale=False)
    st.plotly_chart(chart, use_container_width=True)
    st.dataframe(
        levers,
        hide_index=True,
        use_container_width=True,
        column_config={
            "New probability": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Change in risk (pts)": st.column_config.NumberColumn(format="%+.1f"),
        },
    )
    st.caption(
        "Each offer changes one thing and asks the model again. It shows how the model responds, "
        "not a measured causal effect: validate offers with a controlled campaign."
    )
