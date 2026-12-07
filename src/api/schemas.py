"""Pydantic schemas for the batch inference API input and output."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Categorical types: every value accepted by the IBM Telco dataset.
# Any value outside these sets returns HTTP 422 automatically.
# ---------------------------------------------------------------------------

YesNo = Literal["Yes", "No"]
YesNoPhone = Literal["Yes", "No", "No phone service"]
YesNoInternet = Literal["Yes", "No", "No internet service"]


class CustomerFeatures(BaseModel):
    """Features of one customer for churn prediction."""

    gender: Literal["Male", "Female"] = Field(
        ...,
        alias="Gender",
        examples=["Male", "Female"],
    )
    senior_citizen: YesNo = Field(..., alias="Senior Citizen", examples=["Yes", "No"])
    partner: YesNo = Field(..., alias="Partner", examples=["Yes", "No"])
    dependents: YesNo = Field(..., alias="Dependents", examples=["Yes", "No"])
    tenure_months: float = Field(..., alias="Tenure Months", ge=0, examples=[12])
    phone_service: YesNo = Field(..., alias="Phone Service", examples=["Yes", "No"])
    multiple_lines: YesNoPhone = Field(
        ..., alias="Multiple Lines", examples=["Yes", "No", "No phone service"]
    )
    internet_service: Literal["DSL", "Fiber optic", "No"] = Field(
        ..., alias="Internet Service", examples=["DSL", "Fiber optic", "No"]
    )
    online_security: YesNoInternet = Field(
        ..., alias="Online Security", examples=["Yes", "No", "No internet service"]
    )
    online_backup: YesNoInternet = Field(
        ..., alias="Online Backup", examples=["Yes", "No", "No internet service"]
    )
    device_protection: YesNoInternet = Field(
        ..., alias="Device Protection", examples=["Yes", "No", "No internet service"]
    )
    tech_support: YesNoInternet = Field(
        ..., alias="Tech Support", examples=["Yes", "No", "No internet service"]
    )
    streaming_tv: YesNoInternet = Field(
        ..., alias="Streaming TV", examples=["Yes", "No", "No internet service"]
    )
    streaming_movies: YesNoInternet = Field(
        ..., alias="Streaming Movies", examples=["Yes", "No", "No internet service"]
    )
    contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ...,
        alias="Contract",
        examples=["Month-to-month", "One year", "Two year"],
    )
    paperless_billing: YesNo = Field(
        ..., alias="Paperless Billing", examples=["Yes", "No"]
    )
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(
        ...,
        alias="Payment Method",
        examples=["Electronic check", "Mailed check", "Bank transfer (automatic)"],
    )
    monthly_charges: float = Field(..., alias="Monthly Charges", ge=0, examples=[65.0])
    total_charges: float = Field(..., alias="Total Charges", ge=0, examples=[780.0])
    # Not a model input: CLTV is economic metadata (campaign value), accepted but not scored.
    cltv: Optional[float] = Field(None, alias="CLTV", ge=0, examples=[3500])

    model_config = {"populate_by_name": True}


class PredictionResult(BaseModel):
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_label: int = Field(..., ge=0, le=1)


class BatchPredictRequest(BaseModel):
    records: List[CustomerFeatures] = Field(..., min_length=1)


class BatchPredictResponse(BaseModel):
    model: str
    model_version: Optional[str] = None
    threshold: float
    n_records: int
    predictions: List[PredictionResult]


class DriftStatusResponse(BaseModel):
    enabled: bool
    window_records: int
    report: Optional[dict] = None


class HealthResponse(BaseModel):
    status: str
    model: str
    model_version: Optional[str] = None
    model_path: str
    model_uri: str
    threshold: float
