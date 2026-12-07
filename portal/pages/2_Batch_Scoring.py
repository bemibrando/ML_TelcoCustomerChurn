"""Batch scoring: upload customers, score them, explore segments, accuracy and drift."""

from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from portal.lib.client import describe_error  # noqa: E402
from portal.lib.insights import (  # noqa: E402
    RISK_BANDS,
    average_precision,
    campaign_value,
    classification_summary,
    risk_band,
    roc_auc,
    threshold_curve,
)
from portal.lib.schema import (  # noqa: E402
    REQUIRED_COLUMNS,
    apply_column_order,
    detect_label,
    match_columns,
    to_records,
    validate_frame,
)
from portal.lib.ui import (  # noqa: E402
    ACTIVATION_COST,
    BAND_COLORS,
    RETENTION_RATE,
    require_health,
    setup_page,
    status_badge,
)

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "samples" / "customers_sample.csv"

client = setup_page("Batch scoring", ":material/upload_file:")
st.title("Batch scoring")
st.caption(
    "Upload a file of customers to score them all. If it includes the real outcome "
    "(`Churn Value` or `Churn Label`), the page also shows how well the model did."
)
health = require_health(client)
threshold = float(health["threshold"])

# ---------------------------------------------------------------------------
# 1. Upload
# ---------------------------------------------------------------------------
upload_col, sample_col = st.columns([3, 1])
uploaded = upload_col.file_uploader("Customers file", type=["csv", "xlsx"])
with sample_col:
    st.markdown("**No file at hand?**")
    if SAMPLE_PATH.exists():
        st.download_button(
            "Download sample CSV",
            SAMPLE_PATH.read_bytes(),
            file_name="customers_sample.csv",
            icon=":material/download:",
            help="200 held-out IBM customers with their real outcome.",
        )
        use_sample = st.toggle("Use the sample", key="use_sample")
    else:
        use_sample = False

with st.expander("Required columns and file format", icon=":material/table_view:"):
    st.markdown(
        "Columns are matched by name, ignoring case, spaces and underscores "
        "(`tenure_months` = `Tenure Months`). Required:\n\n"
        + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS)
        + "\n\nOptional: `CustomerID` (shown in results), `CLTV` (campaign economics), and the "
        "real outcome `Churn Value` (0/1) or `Churn Label` (Yes/No)."
    )
    column_order = st.text_input(
        "File has no header? Give the column names in order, comma-separated",
        placeholder="CustomerID, Gender, Senior Citizen, ...",
    )

source_name = None
if uploaded is not None:
    source_name, raw_bytes = uploaded.name, uploaded.getvalue()
elif use_sample:
    source_name, raw_bytes = SAMPLE_PATH.name, SAMPLE_PATH.read_bytes()
if source_name is None:
    st.info("Upload a file (or use the sample) to start.", icon=":material/arrow_upward:")
    st.stop()


@st.cache_data(show_spinner=False)
def read_table(name: str, data: bytes, headerless: bool) -> pd.DataFrame:
    header = None if headerless else "infer"
    if name.lower().endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(data), header=None if headerless else 0)
    return pd.read_csv(io.BytesIO(data), header=header, dtype=str, keep_default_na=False)


try:
    raw = read_table(source_name, raw_bytes, bool(column_order.strip()))
    if column_order.strip():
        raw = apply_column_order(raw, column_order)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not read `{source_name}`: {exc}")
    st.stop()

table, missing = match_columns(raw)
st.markdown(f"**{source_name}**: {len(table):,} rows × {table.shape[1]} columns")
if missing:
    st.error(
        "Missing required columns: " + ", ".join(f"`{c}`" for c in missing)
        + ". Rename them, or give the column order above if the file has no header."
    )
    st.stop()

# ---------------------------------------------------------------------------
# 2. Validate
# ---------------------------------------------------------------------------
checked = validate_frame(table)
label_name, labels = detect_label(checked.valid)
if checked.n_invalid_rows:
    st.warning(
        f"{checked.n_invalid_rows:,} row(s) have invalid values and will be skipped; "
        f"{len(checked.valid):,} valid row(s) will be scored."
    )
    st.dataframe(checked.errors, hide_index=True, use_container_width=True, height=min(35 * (len(checked.errors) + 1), 250))
else:
    st.success(f"All {len(checked.valid):,} rows are valid.", icon=":material/check_circle:")
if label_name:
    st.caption(f"Real outcome found in `{label_name}`: accuracy will be shown after scoring.")

if checked.valid.empty:
    st.stop()

run_key = (source_name, len(raw_bytes), hash(raw_bytes), column_order)
if st.button(f"Score {len(checked.valid):,} customers", type="primary", icon=":material/bolt:"):
    records = to_records(checked.valid)
    progress = st.progress(0.0, text="Scoring…")
    try:
        response = client.predict_many(
            records, on_progress=lambda done, total: progress.progress(done / total, text=f"Scored {done:,} of {total:,}")
        )
        drift = client.drift_check(records) if len(records) >= 100 else None
    except Exception as exc:  # noqa: BLE001
        progress.empty()
        st.error(describe_error(exc))
        st.stop()
    progress.empty()
    scored = checked.valid.copy()
    scored["churn_probability"] = [p["churn_probability"] for p in response["predictions"]]
    scored["flagged"] = scored["churn_probability"] >= threshold
    scored["risk_band"] = [risk_band(p, threshold) for p in scored["churn_probability"]]
    st.session_state["batch"] = {"key": run_key, "scored": scored, "labels": labels, "drift": drift}

batch = st.session_state.get("batch")
if not batch or batch["key"] != run_key:
    st.stop()

scored: pd.DataFrame = batch["scored"]
labels = batch["labels"]
probability = scored["churn_probability"].to_numpy()

# ---------------------------------------------------------------------------
# 3. Results
# ---------------------------------------------------------------------------
st.divider()
summary = st.columns(4)
summary[0].metric("Customers scored", f"{len(scored):,}")
summary[1].metric(
    "Flagged for campaign",
    f"{scored['flagged'].sum():,} ({scored['flagged'].mean():.0%})",
    help=f"Churn probability ≥ {threshold:.2f}.",
)
summary[2].metric("Average churn probability", f"{probability.mean():.1%}")
if "CLTV" in scored.columns and scored["CLTV"].notna().any():
    economics = scored[scored["flagged"]].apply(
        lambda row: campaign_value(row["churn_probability"], row["CLTV"],
                                   activation_cost=ACTIVATION_COST, retention_rate=RETENTION_RATE),
        axis=1,
    ).dropna()
    net = sum(e["net"] for e in economics)
    summary[3].metric(
        "Expected campaign net",
        f"{net:,.0f}",
        help=f"Sum over flagged customers of p × CLTV × {RETENTION_RATE:.0%} − {ACTIVATION_COST:g} per contact.",
    )
else:
    summary[3].metric("Expected campaign net", "—", help="Add a CLTV column to estimate it.")

tabs = st.tabs(["Customers", "Segments", "Accuracy", "Drift"])

with tabs[0]:
    band_filter = st.multiselect("Risk bands", RISK_BANDS, default=list(RISK_BANDS))
    view = scored[scored["risk_band"].isin(band_filter)].sort_values("churn_probability", ascending=False)
    first = [c for c in ("CustomerID", "_source_row") if c in view.columns]
    columns = first + ["churn_probability", "risk_band", "flagged", "Contract", "Tenure Months",
                       "Monthly Charges", "Internet Service", "Payment Method"]
    if label_name:
        view = view.assign(actual=labels.loc[view.index].map({1: "Churned", 0: "Stayed"}))
        columns.append("actual")
    st.dataframe(
        view[columns].rename(columns={"_source_row": "row"}),
        hide_index=True,
        use_container_width=True,
        height=420,
        column_config={
            "churn_probability": st.column_config.ProgressColumn("Churn probability", format="percent", min_value=0, max_value=1),
            "risk_band": "Risk band",
            "flagged": st.column_config.CheckboxColumn("Flagged"),
        },
    )
    export = scored.drop(columns=["_source_row"]).copy()
    st.download_button(
        "Download scored file (CSV)",
        export.to_csv(index=False).encode("utf-8"),
        file_name=f"scored_{Path(source_name).stem}.csv",
        icon=":material/download:",
    )

with tabs[1]:
    hist = px.histogram(scored, x="churn_probability", nbins=40, color="risk_band",
                        color_discrete_map=BAND_COLORS, category_orders={"risk_band": list(RISK_BANDS)})
    hist.add_vline(x=threshold, line_color="#c62828", annotation_text="threshold")
    hist.update_layout(height=320, xaxis_tickformat=".0%", xaxis_title="Churn probability",
                       yaxis_title="Customers", legend_title="Risk band", margin={"t": 30})
    st.plotly_chart(hist, use_container_width=True)

    segment = st.selectbox(
        "Break down by",
        ["Contract", "Internet Service", "Payment Method", "Tenure group", "Senior Citizen", "Dependents", "Paperless Billing"],
    )
    data = scored.assign(**{"Tenure group": pd.cut(scored["Tenure Months"], [-1, 12, 24, 48, 200],
                                                    labels=["0-12 m", "13-24 m", "25-48 m", "49+ m"])})
    grouped = data.groupby(segment, observed=True).agg(
        customers=("churn_probability", "size"),
        flagged_share=("flagged", "mean"),
        avg_probability=("churn_probability", "mean"),
    ).reset_index()
    if label_name:
        grouped = grouped.merge(
            data.assign(actual=labels).groupby(segment, observed=True)["actual"].mean().rename("actual_churn_rate").reset_index(),
            on=segment,
        )
    left, right = st.columns([1, 1])
    melted = grouped.melt(id_vars=segment, value_vars=[c for c in ("flagged_share", "actual_churn_rate") if c in grouped],
                          var_name="measure", value_name="share")
    bars = px.bar(melted, x=segment, y="share", color="measure", barmode="group",
                  color_discrete_map={"flagged_share": "#ef6c00", "actual_churn_rate": "#37474f"},
                  labels={"measure": ""})
    bars.for_each_trace(lambda t: t.update(name={"flagged_share": "Flagged by model", "actual_churn_rate": "Actually churned"}[t.name]))
    bars.update_layout(height=340, yaxis_tickformat=".0%", yaxis_title=None, margin={"t": 20})
    left.plotly_chart(bars, use_container_width=True)
    right.dataframe(
        grouped,
        hide_index=True,
        use_container_width=True,
        column_config={
            "flagged_share": st.column_config.NumberColumn("Flagged", format="percent"),
            "avg_probability": st.column_config.NumberColumn("Avg. probability", format="percent"),
            "actual_churn_rate": st.column_config.NumberColumn("Actual churn", format="percent"),
        },
    )

with tabs[2]:
    if not label_name:
        st.info("Add a `Churn Value` (0/1) or `Churn Label` (Yes/No) column to see accuracy.")
    else:
        y = labels.to_numpy()
        if source_name == SAMPLE_PATH.name:
            st.warning(
                "The sample customers come from the held-out test split, but the served model was "
                "refitted on all 7,043 customers, so these scores are in-sample and optimistic. "
                "Use new, unseen customers for an honest check.",
                icon=":material/info:",
            )
        picked = st.slider("Decision threshold", 0.05, 0.95, threshold, 0.01,
                           help="Try other thresholds; the API keeps using its own.")
        result = classification_summary(y, probability, picked)
        cols = st.columns(5)
        cols[0].metric("Recall", f"{result['recall']:.1%}", help="Share of real churners the model flagged.")
        cols[1].metric("Precision", f"{result['precision']:.1%}", help="Share of flagged customers who really churned.")
        cols[2].metric("Contacted", f"{result['contacted_share']:.0%}")
        cols[3].metric("ROC-AUC", f"{roc_auc(y, probability):.3f}")
        cols[4].metric("PR-AUC", f"{average_precision(y, probability):.3f}", help=f"Base rate: {y.mean():.1%}")

        matrix_col, curve_col = st.columns([2, 3])
        matrix = np.array([[result["tn"], result["fp"]], [result["fn"], result["tp"]]])
        heat = go.Figure(go.Heatmap(
            z=matrix, x=["Predicted stay", "Predicted churn"], y=["Actually stayed", "Actually churned"],
            text=matrix, texttemplate="%{text}", colorscale="Blues", showscale=False,
        ))
        heat.update_layout(height=300, margin={"t": 20}, yaxis_autorange="reversed")
        matrix_col.plotly_chart(heat, use_container_width=True)
        curve = threshold_curve(y, probability).melt(id_vars="threshold", var_name="metric", value_name="value")
        line = px.line(curve, x="threshold", y="value", color="metric",
                       labels={"metric": ""}, color_discrete_map={"recall": "#2e7d32", "precision": "#1565c0", "contacted_share": "#ef6c00"})
        line.for_each_trace(lambda t: t.update(name={"recall": "Recall", "precision": "Precision", "contacted_share": "Contacted"}[t.name]))
        line.add_vline(x=picked, line_dash="dot")
        line.update_layout(height=300, yaxis_tickformat=".0%", yaxis_title=None, margin={"t": 20})
        curve_col.plotly_chart(line, use_container_width=True)

with tabs[3]:
    drift = batch["drift"]
    if drift is None:
        st.info("Drift needs at least 100 customers in the batch.")
    elif not drift.get("enabled"):
        st.info("Drift monitoring is off on the API (no reference profile; run `make train`).")
    else:
        report = drift["report"]
        st.markdown(
            f"This batch vs. the training data: {status_badge(report['status'])}",
            unsafe_allow_html=True,
        )
        st.caption(
            "PSI < 0.1 stable · 0.1–0.25 moderate shift · ≥ 0.25 drift. "
            + (f"Drifted: {', '.join(report['drifted_features'])}." if report["drifted_features"] else "No feature drifted.")
        )
        features = pd.DataFrame(
            [{"feature": k, "psi": v["psi"], "status": v["status"]} for k, v in report["features"].items() if v.get("psi") is not None]
        ).sort_values("psi")
        if report.get("prediction"):
            features = pd.concat([features, pd.DataFrame([{"feature": "▶ predictions", "psi": report["prediction"]["psi"],
                                                            "status": report["prediction"]["status"]}])])
        chart = px.bar(features, x="psi", y="feature", orientation="h", color="status",
                       color_discrete_map={"ok": "#2e7d32", "warning": "#f9a825", "drift": "#c62828"})
        chart.add_vline(x=0.1, line_dash="dot", line_color="#f9a825")
        chart.add_vline(x=0.25, line_dash="dot", line_color="#c62828")
        chart.update_layout(height=40 + 24 * len(features), yaxis_title=None, xaxis_title="PSI",
                            margin={"t": 10}, showlegend=False)
        st.plotly_chart(chart, use_container_width=True)
