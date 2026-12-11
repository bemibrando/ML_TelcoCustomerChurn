"""Model: what is served, how well it ranks, how the threshold was chosen, and its limits."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from portal.lib.client import describe_error  # noqa: E402
from portal.lib.schema import FIELD_BY_NAME  # noqa: E402
from portal.lib.ui import ACCENT, INK, get_client, page_header, require_health, section  # noqa: E402

client = get_client()
page_header(
    "About the model",
    "MLP tuned with Optuna",
    "A small PyTorch network inside a scikit-learn pipeline, tuned for PR-AUC and served with a "
    "decision threshold chosen for campaign ROI. Every number here is read from the API, which "
    "reads the files the training pipeline wrote.",
)
require_health(client)
try:
    info = client.model_info()
except Exception as exc:  # noqa: BLE001
    st.error(describe_error(exc))
    st.stop()

cv = info["tuning"]["cv"]
threshold_opt = info["threshold_optimization"]
econ = threshold_opt["metrics"]
threshold = info["threshold"]

tabs = st.tabs(["Performance", "Decision & economics", "Inputs & features", "Limitations", "Versions"])

# ---------------------------------------------------------------------------
with tabs[0]:
    section(
        "Cross-validated performance",
        f"{info['tuning']['cv_folds']}-fold stratified CV on the 70% training split, best of "
        f"{info['tuning']['n_trials']} Optuna trials (trial {info['tuning']['best_trial']}). "
        "Recall, precision and F1 at a 0.5 cut-off.",
    )
    labels = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "recall": "Recall", "precision": "Precision", "f1_score": "F1"}
    cols = st.columns(3)
    for col, key in zip(cols, ("pr_auc", "roc_auc")):
        col.metric(labels[key], f"{cv[key]['mean']:.3f}", f"± {cv[key]['std']:.3f} across folds",
                   delta_color="off", delta_arrow="off", border=True)
    cols[2].metric("Best trial", f"#{info['tuning']['best_trial']}", f"of {info['tuning']['n_trials']}",
                   delta_color="off", delta_arrow="off", border=True)

    frame = pd.DataFrame([{"metric": labels[k], "mean": v["mean"], "std": v["std"]} for k, v in cv.items()])
    chart = go.Figure(go.Bar(
        x=frame["metric"], y=frame["mean"], error_y={"type": "data", "array": frame["std"], "color": INK},
        marker_color=[ACCENT if m in ("PR-AUC", "ROC-AUC") else "#9fc7c2" for m in frame["metric"]],
        text=frame["mean"].map(lambda v: f"{v:.3f}"), textposition="outside",
    ))
    chart.add_hline(y=0.265, line_dash="dot", line_color="#b3261e",
                    annotation_text="random model: PR-AUC = base churn rate (26.5%)", annotation_position="bottom right")
    chart.update_layout(height=360, yaxis_range=[0, 1.05], yaxis_tickformat=".0%", yaxis_title=None)
    st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})

    st.info(
        "**Why 0.69 and not 0.94?** An earlier version used `Churn Score`, the output of IBM's own "
        "churn model, as an input. It lifted PR-AUC to 0.94, but the score is not available when a "
        "customer is scored, and the API filled it with 0, so that model flagged no one. It was "
        "removed and the MLP re-tuned. On the untouched 30% holdout the current configuration "
        "reaches PR-AUC 0.671 and ROC-AUC 0.854 (`docs/model_card.md`).",
        icon=":material/lightbulb:",
    )

# ---------------------------------------------------------------------------
with tabs[1]:
    section(
        f"Threshold {threshold:.2f}, chosen for campaign ROI",
        f"Out-of-fold predictions on the training split, scored at every threshold with "
        f"{threshold_opt['activation_cost']:g} per contact and a "
        f"{threshold_opt['retention_rate']:.0%} retention rate. The threshold with the best ROI wins.",
    )
    total = sum(econ[k] for k in ("tp", "fp", "fn", "tn"))
    contacted = (econ["tp"] + econ["fp"]) / total
    row = st.columns(4)
    row[0].metric("Recall", f"{econ['recall']:.1%}", border=True, help="Share of churners the campaign reaches.")
    row[1].metric("Precision", f"{econ['precision']:.1%}", border=True,
                  help="Share of contacted customers who would really churn.")
    row[2].metric("Contacted", f"{contacted:.0%}", border=True, help="Share of all customers contacted.")
    row[3].metric("ROI", f"{econ['roi']:.2f}", border=True,
                  help="Net impact divided by the total contact cost.")

    left, right = st.columns([2, 3], gap="large")
    with left:
        matrix = np.array([[econ["tn"], econ["fp"]], [econ["fn"], econ["tp"]]], dtype=int)
        heat = go.Figure(go.Heatmap(
            z=matrix, x=["Not contacted", "Contacted"], y=["Stayed", "Churned"],
            text=[[f"{v:,}" for v in r] for r in matrix], texttemplate="%{text}",
            textfont={"size": 20}, colorscale=[[0, "#f0f3f2"], [1, ACCENT]], showscale=False,
        ))
        heat.update_layout(height=320, yaxis_autorange="reversed", title="Who gets contacted")
        st.plotly_chart(heat, width="stretch", config={"displayModeBar": False})
    with right:
        waterfall = go.Figure(go.Waterfall(
            orientation="v",
            measure=["relative", "relative", "relative", "total"],
            x=["Recovered", "Missed churners", "Contact cost", "Net impact"],
            y=[econ["vrec"], -econ["vp"], -econ["total_campaign_cost"], 0],
            text=[f"{econ['vrec']:,.0f}", f"−{econ['vp']:,.0f}", f"−{econ['total_campaign_cost']:,.0f}",
                  f"{econ['iel']:,.0f}"],
            textposition="outside",
            increasing={"marker": {"color": ACCENT}},
            decreasing={"marker": {"color": "#e0702a"}},
            totals={"marker": {"color": INK}},
            connector={"line": {"color": "#c9d3d0"}},
        ))
        waterfall.update_layout(height=320, title="Campaign economics", yaxis_title=None, showlegend=False)
        st.plotly_chart(waterfall, width="stretch", config={"displayModeBar": False})
    st.caption(
        f"Recovered value = Σ p × CLTV over the churners contacted × retention rate. Lost value = "
        f"Σ p × CLTV over churners missed. Contact cost = contacts × {threshold_opt['activation_cost']:g}, "
        f"of which {econ['vd']:,.0f} goes to customers who would have stayed. Definitions: `docs/KPI.md`."
    )

# ---------------------------------------------------------------------------
with tabs[2]:
    section("What the model sees")
    left, right = st.columns([3, 2], gap="large")
    with left:
        inputs = pd.DataFrame([
            {"input": name,
             "type": FIELD_BY_NAME[name].kind if name in FIELD_BY_NAME else "",
             "values": ", ".join(FIELD_BY_NAME[name].options) if name in FIELD_BY_NAME and FIELD_BY_NAME[name].options else "≥ 0"}
            for name in info["inputs"]["required"]
        ])
        st.markdown(f"**{len(inputs)} inputs from the API request**")
        st.dataframe(inputs, hide_index=True, width="stretch", height=420)
    with right:
        st.markdown(f"**{len(info['inputs']['engineered_features'])} engineered features**")
        st.dataframe(
            pd.DataFrame({"feature": [f.replace("_", " ").capitalize() for f in info["inputs"]["engineered_features"]]}),
            hide_index=True, width="stretch",
        )
        st.markdown("**Left out on purpose**")
        reasons = {
            "Churn Score": "another model's output; not available when scoring (leakage)",
            "Churn Reason": "only known after the customer left",
            "Churn Label": "the target itself",
            "CLTV": "used for campaign economics, not as a predictor",
        }
        st.dataframe(
            pd.DataFrame([{"column": c, "why": reasons.get(c, "")} for c in info["inputs"]["excluded"]]
                         + [{"column": "City, ZIP, coordinates", "why": "dropped by the geo step (1,129 cities, leakage risk)"}]),
            hide_index=True, width="stretch",
        )

    section("Architecture and hyperparameters")
    params = info["hyperparameters"]
    pipeline_steps = st.columns(5)
    steps = [
        ("Feature engineering", "11 derived features"),
        ("Geo step", "drop location columns"),
        ("One-hot + scaling", "categorical → binary"),
        ("SelectKBest", f"keep {params.get('selector_k')} features"),
        ("MLP", f"{params.get('hidden_dim')} {params.get('activation')} units · dropout {params.get('dropout')}"),
    ]
    for col, (title, detail) in zip(pipeline_steps, steps):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(detail)
    st.dataframe(
        pd.DataFrame([{"parameter": k, "value": f"{v:.2e}" if isinstance(v, float) and v < 0.01 else v}
                      for k, v in params.items()]).astype(str),
        hide_index=True, width="stretch",
    )
    reference = info.get("drift_reference")
    if reference:
        st.caption(
            f"Drift reference profile: {reference['rows']:,} customers, built {reference['created_at']}; "
            f"mean predicted probability {reference['mean_probability']:.1%}."
        )

# ---------------------------------------------------------------------------
with tabs[3]:
    section("Known limitations")
    limits = [
        (":material/group:", "Customers with dependents",
         "Lower recall than for customers without dependents: more of their churners are missed."),
        (":material/contract:", "Two-year contracts",
         "Churn is rare there, and the model catches fewer than half of those churners."),
        (":material/campaign:", "A wide campaign",
         f"At {threshold:.2f} about {contacted:.0%} of customers are contacted. Cheap contacts make "
         "that pay off; with limited capacity, raise the threshold."),
        (":material/science:", "What-if levers are not causal",
         "The Predict page shows how the model responds to an offer, not what the offer would do."),
        (":material/monitoring:", "Drift is not performance",
         "Real churn outcomes arrive months later; until then only input and prediction drift are measured."),
        (":material/database:", "One snapshot of data",
         "The IBM dataset has no dates, so there is no out-of-time validation yet."),
    ]
    grid = st.columns(3)
    for index, (icon, title, text) in enumerate(limits):
        with grid[index % 3].container(border=True, height="stretch"):
            st.markdown(f"**{icon} {title}**")
            st.caption(text)
    st.caption("Fairness metrics by group and the full analysis: `docs/model_card.md`.")

# ---------------------------------------------------------------------------
with tabs[4]:
    section(
        "Versions and promotion",
        "Every `make train` registers a version in the MLflow Model Registry, with its threshold, "
        "metrics and drift reference. The champion is served; a new version waits as the "
        "challenger until it is promoted. Promotion copies the version into models/production "
        "and the API reloads it without a restart.",
    )
    if note := st.session_state.pop("version_note", None):
        st.success(note, icon=":material/check_circle:")
    try:
        state = client.list_models()
    except Exception as exc:  # noqa: BLE001
        st.warning(f"{describe_error(exc)}\n\nThe registry lives in MLflow (`make mlflow`, or the "
                   "`mlflow` service in Docker).", icon=":material/cloud_off:")
        state = None

    if state is not None and not state["versions"]:
        st.info("No versions registered yet. Run `make register-current` to adopt the served model, "
                "or `make train` to train and register one.")
    elif state is not None:
        aliases = st.columns(4)
        aliases[0].metric("Serving", f"v{state['serving']}" if state.get("serving") else "unversioned",
                          border=True, help="The version loaded by this API process.")
        for col, (label, key) in zip(aliases[1:], [("Champion", "champion"), ("Challenger", "challenger"),
                                                   ("Previous", "previous")]):
            col.metric(label, f"v{state[key]}" if state[key] else "—", border=True)

        rows = pd.DataFrame([
            {
                "version": f"v{v['version']}",
                "aliases": ", ".join(v["aliases"]) or "",
                "created (UTC)": v["created_at"].replace("T", " ")[:16],
                "threshold": v["threshold"],
                "CV PR-AUC": v["metrics"].get("cv_pr_auc"),
                "CV ROC-AUC": v["metrics"].get("cv_roc_auc"),
                "recall @ threshold": v["metrics"].get("oof_recall"),
                "ROI": v["metrics"].get("roi"),
                "last promoted": (v["promoted_at"] or "").replace("T", " ")[:16],
            }
            for v in state["versions"]
        ])
        st.dataframe(
            rows, hide_index=True, width="stretch",
            column_config={
                "CV PR-AUC": st.column_config.NumberColumn(format="%.3f"),
                "CV ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
                "recall @ threshold": st.column_config.NumberColumn(format="percent"),
                "ROI": st.column_config.NumberColumn(format="%.2f"),
            },
        )

        by_version = {v["version"]: v for v in state["versions"]}
        champion = by_version.get(state["champion"] or "")
        challenger = by_version.get(state["challenger"] or "")
        if champion and challenger:
            st.markdown(f"**Challenger v{challenger['version']} vs. champion v{champion['version']}**")
            compare = st.columns(4)
            for col, (key, label, fmt) in zip(compare, [("cv_pr_auc", "CV PR-AUC", "{:.3f}"),
                                                        ("cv_roc_auc", "CV ROC-AUC", "{:.3f}"),
                                                        ("oof_recall", "Recall @ threshold", "{:.1%}"),
                                                        ("roi", "ROI", "{:.2f}")]):
                new, old = challenger["metrics"].get(key), champion["metrics"].get(key)
                if new is None or old is None:
                    continue
                col.metric(label, fmt.format(new), f"{new - old:+.3f} vs. champion", border=True)

        act_left, act_right = st.columns(2, gap="large")
        with act_left.container(border=True):
            st.markdown("**Promote a version**")
            candidates = [v["version"] for v in state["versions"] if v["version"] != state.get("champion")]
            if not candidates:
                st.caption("Only one version is registered.")
            else:
                default = candidates.index(state["challenger"]) if state["challenger"] in candidates else 0
                target = st.selectbox("Version to serve", candidates, index=default,
                                      format_func=lambda v: f"v{v}" + (" (challenger)" if v == state["challenger"] else ""))
                confirmed = st.checkbox(f"I understand v{target} will replace v{state['champion']} for every request.")
                if st.button("Promote", type="primary", icon=":material/upgrade:", disabled=not confirmed):
                    try:
                        result = client.promote(target)
                    except Exception as exc:  # noqa: BLE001
                        st.error(describe_error(exc))
                    else:
                        st.cache_data.clear()
                        st.session_state["version_note"] = (
                            f"v{result['model_version']} is now served (threshold {result['threshold']:.2f}); "
                            f"v{result['previous']} kept as the rollback target."
                        )
                        st.rerun()
        with act_right.container(border=True):
            st.markdown("**Roll back**")
            if state["previous"]:
                st.caption(f"Serve v{state['previous']} again, the champion before the last promotion.")
                if st.button(f"Roll back to v{state['previous']}", icon=":material/undo:"):
                    try:
                        result = client.rollback()
                    except Exception as exc:  # noqa: BLE001
                        st.error(describe_error(exc))
                    else:
                        st.cache_data.clear()
                        st.session_state["version_note"] = f"Rolled back: v{result['model_version']} is served again."
                        st.rerun()
            else:
                st.caption("Nothing to roll back to yet: no version has been replaced.")
        st.caption(f"Registry: `{state['registered_model']}` at `{state['tracking_uri']}`. "
                   "CLI: `make models`, `make promote VERSION=<n>`, `make rollback`.")
