"""Tests for the portal's non-UI logic (portal/lib). Streamlit is not needed."""

import json

import httpx
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from portal.lib.client import ChurnApiClient, describe_error
from portal.lib.insights import (
    average_precision,
    campaign_value,
    classification_summary,
    retention_levers,
    risk_band,
    roc_auc,
)
from portal.lib.schema import (
    NO_INTERNET,
    NO_PHONE,
    REQUIRED_COLUMNS,
    apply_column_order,
    detect_label,
    enforce_dependencies,
    match_columns,
    parse_row,
    to_records,
    validate_frame,
)

CUSTOMER = {
    "Gender": "Female",
    "Senior Citizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "Tenure Months": 6,
    "Contract": "Month-to-month",
    "Paperless Billing": "Yes",
    "Payment Method": "Electronic check",
    "Monthly Charges": 80.0,
    "Total Charges": 480.0,
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "Fiber optic",
    "Online Security": "No",
    "Online Backup": "No",
    "Device Protection": "No",
    "Tech Support": "No",
    "Streaming TV": "No",
    "Streaming Movies": "No",
}


def frame(rows=2, **overrides):
    data = pd.DataFrame([CUSTOMER] * rows).astype(str)
    for column, values in overrides.items():
        data[column] = values
    return data


def test_match_columns_ignores_case_spaces_and_underscores():
    df = frame().rename(columns=lambda c: c.lower().replace(" ", "_"))
    renamed, missing = match_columns(df.rename(columns={"tenure_months": "tenure"}))
    assert missing == []
    assert list(renamed.columns) == list(REQUIRED_COLUMNS)


def test_match_columns_reports_missing():
    _, missing = match_columns(frame().drop(columns=["Contract", "Gender"]))
    assert missing == ["Gender", "Contract"]


def test_apply_column_order_checks_length():
    df = pd.DataFrame([[1, 2]])
    assert list(apply_column_order(df, "a, b").columns) == ["a", "b"]
    with pytest.raises(ValueError, match="2 columns"):
        apply_column_order(df, "a")


def test_validate_frame_coerces_and_reports_bad_cells():
    df = frame(
        3,
        **{
            "Total Charges": ["", "100.5", "abc"],
            "Contract": ["month-to-month", "Weekly", "Two year"],
            "Monthly Charges": ["80", "-1", "70"],
        },
    )
    result = validate_frame(df)

    assert result.n_invalid_rows == 2
    assert set(result.errors["row"]) == {2, 3}
    assert len(result.valid) == 1
    row = result.valid.iloc[0]
    assert row["Total Charges"] == 0.0  # blank = new customer
    assert row["Contract"] == "Month-to-month"  # case fixed
    assert row["_source_row"] == 1


def test_detect_label_accepts_values_and_labels():
    name, labels = detect_label(pd.DataFrame({"Churn Label": ["Yes", "No"]}))
    assert name == "Churn Label" and labels.tolist() == [1, 0]
    assert detect_label(pd.DataFrame({"Churn Value": ["1", "maybe"]})) == (None, None)


def test_to_records_drops_missing_cltv():
    df = validate_frame(frame(2)).valid.assign(CLTV=[3000.0, np.nan])
    records = to_records(df)
    assert records[0]["CLTV"] == 3000.0
    assert "CLTV" not in records[1]
    assert set(records[1]) == set(REQUIRED_COLUMNS)


def test_enforce_dependencies_matches_training_data():
    no_services = enforce_dependencies({**CUSTOMER, "Phone Service": "No", "Internet Service": "No"})
    assert no_services["Multiple Lines"] == NO_PHONE
    assert no_services["Tech Support"] == NO_INTERNET

    restored = enforce_dependencies({**no_services, "Phone Service": "Yes", "Internet Service": "DSL"})
    assert restored["Multiple Lines"] == "No"
    assert restored["Tech Support"] == "No"


def test_parse_row_maps_names_and_values():
    record = parse_row("tenure_months, contract, Monthly Charges", "12, two year, 70")
    assert record == {"Tenure Months": 12, "Contract": "Two year", "Monthly Charges": 70.0}
    with pytest.raises(ValueError, match="not one of"):
        parse_row("Contract", "Weekly")
    with pytest.raises(ValueError, match="2 column names but 1 values"):
        parse_row("Contract, Gender", "One year")


def test_retention_levers_for_a_high_risk_profile():
    names = [lever.name for lever in retention_levers(CUSTOMER)]
    assert names == [
        "One-year contract",
        "Two-year contract",
        "Automatic payment",
        "Add tech support",
        "Add online security",
        "Support bundle",
        "10% discount",
    ]
    discount = retention_levers(CUSTOMER)[-1].record
    assert discount["Monthly Charges"] == 72.0


def test_retention_levers_skip_offers_that_do_not_apply():
    loyal = {**CUSTOMER, "Contract": "Two year", "Payment Method": "Bank transfer (automatic)",
             "Internet Service": "No"}
    assert [lever.name for lever in retention_levers(enforce_dependencies(loyal))] == ["10% discount"]


def test_risk_band_uses_threshold():
    assert [risk_band(p, 0.21) for p in (0.1, 0.3, 0.6, 0.9)] == ["Low", "Medium", "High", "Very high"]


def test_campaign_value():
    value = campaign_value(0.5, 4000, activation_cost=50, retention_rate=0.1)
    assert value == {"value_at_risk": 2000.0, "expected_recovered": 200.0, "net": 150.0, "roi": 3.0}
    assert campaign_value(0.5, None, activation_cost=50, retention_rate=0.1) is None


def test_metrics_match_scikit_learn():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    p = np.round(rng.random(400), 2)  # ties on purpose
    assert roc_auc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert average_precision(y, p) == pytest.approx(average_precision_score(y, p))

    summary = classification_summary(np.array([1, 1, 0, 0]), np.array([0.9, 0.1, 0.8, 0.2]), 0.5)
    assert (summary["tp"], summary["fn"], summary["fp"], summary["tn"]) == (1, 1, 1, 1)
    assert summary["recall"] == 0.5 and summary["contacted_share"] == 0.5


def test_client_scores_in_chunks_and_merges():
    calls = []
    tracked = []

    def handler(request: httpx.Request) -> httpx.Response:
        records = json.loads(request.content)["records"]
        calls.append(len(records))
        tracked.append(request.url.params.get("track"))
        return httpx.Response(200, json={
            "model": "MLP Optuna", "threshold": 0.21, "n_records": len(records),
            "predictions": [{"churn_probability": 0.5, "churn_label": 1}] * len(records),
        })

    client = ChurnApiClient("http://api", transport=httpx.MockTransport(handler))
    progress = []
    result = client.predict_many([CUSTOMER] * 5, chunk_size=2, on_progress=lambda d, t: progress.append(d))

    assert calls == [2, 2, 1]
    assert progress == [2, 4, 5]
    assert result["n_records"] == 5 and result["threshold"] == 0.21
    assert tracked == ["true", "true", "true"]

    client.predict([CUSTOMER], track=False)
    assert tracked[-1] == "false"


def test_describe_error_reads_validation_details():
    request = httpx.Request("POST", "http://api/predict")
    response = httpx.Response(422, request=request, json={"detail": [
        {"loc": ["body", "records", 0, "Contract"], "msg": "Input should be 'One year'"}
    ]})
    error = httpx.HTTPStatusError("bad", request=request, response=response)
    assert describe_error(error) == "API error 422: records → 0 → Contract: Input should be 'One year'"


# ---------------------------------------------------------------------------
# Drift simulator (portal/lib/simulate.py)
# ---------------------------------------------------------------------------

from portal.lib.simulate import CategoricalShift, NumericShift, apply_shifts  # noqa: E402


def customers(n=100):
    rows = []
    for i in range(n):
        rows.append({**CUSTOMER, "Tenure Months": 10 + i % 20, "Monthly Charges": 50.0 + i % 10,
                     "Contract": ["Month-to-month", "One year", "Two year"][i % 3],
                     "Internet Service": ["DSL", "Fiber optic"][i % 2]})
    data = pd.DataFrame(rows)
    data["Total Charges"] = data["Tenure Months"] * data["Monthly Charges"]
    return data


def test_numeric_shift_scales_adds_and_keeps_total_consistent():
    base = customers()
    shifted = apply_shifts(base, [NumericShift("Monthly Charges", scale_pct=20, add=5)])

    assert shifted["Monthly Charges"].tolist() == pytest.approx((base["Monthly Charges"] * 1.2 + 5).tolist())
    assert shifted["Total Charges"].tolist() == pytest.approx(
        (shifted["Tenure Months"] * shifted["Monthly Charges"]).round(2).tolist()
    )
    assert base["Monthly Charges"].iloc[0] == 50.0  # input untouched


def test_numeric_shift_clips_at_zero_and_keeps_tenure_integer():
    shifted = apply_shifts(customers(), [NumericShift("Tenure Months", add=-15)])
    assert shifted["Tenure Months"].min() == 0
    assert shifted["Tenure Months"].dtype.kind == "i"


def test_categorical_shift_moves_the_requested_share():
    base = customers(300)
    shifted = apply_shifts(base, [CategoricalShift("Contract", "Month-to-month", 0.5)], seed=1)

    others_before = (base["Contract"] != "Month-to-month").sum()
    moved = (shifted["Contract"] == "Month-to-month").sum() - (base["Contract"] == "Month-to-month").sum()
    assert moved == round(others_before * 0.5)
    assert apply_shifts(base, [CategoricalShift("Contract", "Month-to-month", 0.5)], seed=1).equals(shifted)


def test_categorical_shift_keeps_services_consistent():
    shifted = apply_shifts(customers(), [CategoricalShift("Internet Service", "No", 1.0)])
    assert (shifted["Internet Service"] == "No").all()
    assert (shifted["Tech Support"] == NO_INTERNET).all()


def test_shift_rejects_unknown_values():
    with pytest.raises(ValueError, match="not one of"):
        apply_shifts(customers(), [CategoricalShift("Contract", "Weekly", 0.5)])
    with pytest.raises(ValueError, match="Unknown feature"):
        apply_shifts(customers(), [NumericShift("Salary", scale_pct=10)])
