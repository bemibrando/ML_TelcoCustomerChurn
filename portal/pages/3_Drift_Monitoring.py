"""Drift monitoring: the API's rolling window of recent traffic vs. the training data."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from portal.lib.client import describe_error  # noqa: E402
from portal.lib.ui import GRAFANA_URL, require_health, setup_page, status_badge  # noqa: E402

client = setup_page("Drift monitoring", ":material/monitoring:")
st.title("Drift monitoring")
st.caption(
    "Every customer the API scores goes into a rolling window (the latest 1,000 by default). "
    "The window is compared with the training data: if today's customers look different, the "
    "model's numbers may no longer hold."
)
require_health(client)

refresh = st.button("Recompute now", icon=":material/refresh:")
try:
    status = client.drift_status(refresh=refresh)
except Exception as exc:  # noqa: BLE001
    st.error(describe_error(exc))
    st.stop()

if not status["enabled"]:
    st.warning("Drift monitoring is off: the API has no reference profile. Run `make train` and restart the API.")
    st.stop()

report = status.get("report")
if not report:
    st.info(
        f"No check yet: {status['window_records']:,} records in the window. Score some customers "
        "(Predict or Batch scoring pages), then click **Recompute now**. Checks also run "
        "automatically every 100 scored records."
    )
    st.stop()

top = st.columns(4)
top[0].markdown("**Status**")
top[0].markdown(status_badge(report["status"]), unsafe_allow_html=True)
top[1].metric("Records checked", f"{report['n_rows']:,}")
top[2].metric("Drifted features", f"{len(report['drifted_features'])} ({report['drift_share']:.0%})")
prediction = report.get("prediction") or {}
top[3].metric(
    "Prediction PSI",
    f"{prediction.get('psi', float('nan')):.3f}",
    help="Shift of the churn-probability distribution itself.",
)
if report["dataset_drift"]:
    st.error(
        "**Retraining signal raised**: many inputs, or the predictions themselves, moved away "
        "from the training data. Confirm on a full batch and evaluate the model on recent outcomes.",
        icon=":material/warning:",
    )
st.caption(f"Checked at {report['checked_at']} UTC.")

rows = []
for name, result in report["features"].items():
    if result.get("psi") is None:
        continue
    if result["type"] == "numeric":
        detail = f"mean {result['reference_mean']:.1f} → {result['current_mean']:.1f}"
    else:
        current = result["current_shares"]
        reference = result["reference_shares"]
        moved = max(reference, key=lambda k: abs(current.get(k, 0) - reference[k]))
        detail = f"'{moved}' {reference[moved]:.0%} → {current.get(moved, 0):.0%}"
        if result.get("unseen_share"):
            detail += f" · unseen {result['unseen_share']:.0%}"
    rows.append({"feature": name, "type": result["type"], "psi": result["psi"],
                 "status": result["status"], "biggest change": detail})
features = pd.DataFrame(rows).sort_values("psi", ascending=False)

left, right = st.columns([3, 2], gap="large")
chart = px.bar(features.sort_values("psi"), x="psi", y="feature", orientation="h", color="status",
               color_discrete_map={"ok": "#2e7d32", "warning": "#f9a825", "drift": "#c62828"})
chart.add_vline(x=0.1, line_dash="dot", line_color="#f9a825", annotation_text="0.1")
chart.add_vline(x=0.25, line_dash="dot", line_color="#c62828", annotation_text="0.25")
chart.update_layout(height=520, yaxis_title=None, xaxis_title="PSI vs. training data", margin={"t": 30},
                    showlegend=False)
left.plotly_chart(chart, use_container_width=True)
right.dataframe(features, hide_index=True, use_container_width=True, height=520,
                column_config={"psi": st.column_config.NumberColumn("PSI", format="%.3f")})

with st.expander("How to read this", icon=":material/help:"):
    st.markdown(
        """
- **PSI** (population stability index) compares two distributions. Below 0.1 is stable,
  0.1–0.25 is a moderate shift, 0.25 and above is drift.
- A drifting **input** means the customer mix changed (e.g. more month-to-month contracts). It
  matters most when the **predictions** move too: that raises the retraining signal.
- First rule out a data bug (renamed category, unit change), then confirm on a full batch with
  `make drift INPUT=<file>`. Playbook: `docs/monitoring_plan.md`.
"""
    )
st.caption(f"Time series and alerts: [Grafana]({GRAFANA_URL}) → Churn API — Monitoring → Data drift.")
