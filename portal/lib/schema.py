"""Customer input schema for the portal: fields, column matching and validation.

Mirrors the API contract (`src/api/schemas.py`) without importing it: the portal is an
HTTP-only client. The API still validates every request; these checks give earlier,
row-level feedback for uploaded files.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

YES_NO = ["No", "Yes"]
NO_INTERNET = "No internet service"
NO_PHONE = "No phone service"
INTERNET_SERVICES = [
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
]


@dataclass(frozen=True)
class Field:
    name: str
    kind: str  # "category" or "number"
    options: tuple[str, ...] = ()
    default: Any = None
    help: str = ""
    group: str = ""


FIELDS: tuple[Field, ...] = (
    Field("Gender", "category", ("Female", "Male"), "Female", group="Profile"),
    Field("Senior Citizen", "category", tuple(YES_NO), "No", "65 or older.", group="Profile"),
    Field("Partner", "category", tuple(YES_NO), "No", group="Profile"),
    Field("Dependents", "category", tuple(YES_NO), "No", "Lives with dependents.", group="Profile"),
    Field("Tenure Months", "number", default=6, help="Months as a customer.", group="Account"),
    Field(
        "Contract",
        "category",
        ("Month-to-month", "One year", "Two year"),
        "Month-to-month",
        group="Account",
    ),
    Field("Paperless Billing", "category", tuple(YES_NO), "Yes", group="Account"),
    Field(
        "Payment Method",
        "category",
        (
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ),
        "Electronic check",
        group="Account",
    ),
    Field("Monthly Charges", "number", default=80.0, help="Current monthly bill.", group="Account"),
    Field(
        "Total Charges",
        "number",
        default=480.0,
        help="Billed to date. Roughly tenure × monthly charges.",
        group="Account",
    ),
    Field("Phone Service", "category", tuple(YES_NO), "Yes", group="Services"),
    Field("Multiple Lines", "category", ("No", "Yes", NO_PHONE), "No", group="Services"),
    Field(
        "Internet Service",
        "category",
        ("DSL", "Fiber optic", "No"),
        "Fiber optic",
        group="Services",
    ),
    *(
        Field(name, "category", ("No", "Yes", NO_INTERNET), "No", group="Services")
        for name in INTERNET_SERVICES
    ),
)

FIELD_BY_NAME = {f.name: f for f in FIELDS}
REQUIRED_COLUMNS: tuple[str, ...] = tuple(f.name for f in FIELDS)
NUMERIC_COLUMNS: tuple[str, ...] = tuple(f.name for f in FIELDS if f.kind == "number")
OPTIONAL_COLUMNS: tuple[str, ...] = ("CustomerID", "CLTV")
LABEL_CANDIDATES: tuple[str, ...] = ("Churn Value", "Churn Label", "Churn", "Actual Churn")


def normalize_header(name: Any) -> str:
    """'Tenure Months', 'tenure_months' and 'TenureMonths' all map to 'tenuremonths'."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


_CANONICAL = {
    normalize_header(name): name
    for name in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS, *LABEL_CANDIDATES)
}
_CANONICAL.update({"tenure": "Tenure Months", "customerid": "CustomerID", "gender": "Gender"})


def read_table(name: str, data: bytes, headerless: bool = False) -> pd.DataFrame:
    """Read an uploaded CSV/XLSX as text cells (validation does the typing)."""
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data), header=None if headerless else 0, dtype=str)
    return pd.read_csv(io.BytesIO(data), header=None if headerless else "infer", dtype=str, keep_default_na=False)


def match_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Rename columns to the API names (case/spacing-insensitive); return missing required ones."""
    renamed = df.rename(columns=lambda c: _CANONICAL.get(normalize_header(c), c))
    missing = [c for c in REQUIRED_COLUMNS if c not in renamed.columns]
    return renamed, missing


def apply_column_order(df: pd.DataFrame, order: str) -> pd.DataFrame:
    """Name the columns of a file without a usable header (comma-separated names, in order)."""
    names = [name.strip() for name in order.split(",") if name.strip()]
    if len(names) != df.shape[1]:
        raise ValueError(f"The file has {df.shape[1]} columns but {len(names)} names were given.")
    return df.set_axis(names, axis=1)


def enforce_dependencies(record: dict[str, Any]) -> dict[str, Any]:
    """Keep service fields consistent with Phone/Internet service, as in the training data."""
    fixed = dict(record)
    if fixed.get("Phone Service") == "No":
        fixed["Multiple Lines"] = NO_PHONE
    elif fixed.get("Multiple Lines") == NO_PHONE:
        fixed["Multiple Lines"] = "No"
    for name in INTERNET_SERVICES:
        if fixed.get("Internet Service") == "No":
            fixed[name] = NO_INTERNET
        elif fixed.get(name) == NO_INTERNET:
            fixed[name] = "No"
    return fixed


def parse_row(order: str, values: str) -> dict[str, Any]:
    """Parse one pasted row: column names and values, both comma-separated."""
    names = [name.strip() for name in order.split(",") if name.strip()]
    raw = [value.strip() for value in values.split(",")]
    if len(names) != len(raw):
        raise ValueError(f"{len(names)} column names but {len(raw)} values.")
    record: dict[str, Any] = {}
    for name, value in zip(names, raw):
        canonical = _CANONICAL.get(normalize_header(name))
        if canonical not in FIELD_BY_NAME:
            raise ValueError(f"Unknown column: {name}")
        spec = FIELD_BY_NAME[canonical]
        if spec.kind == "number":
            number = float(value) if value else 0.0
            record[canonical] = int(number) if canonical == "Tenure Months" else number
        else:
            match = next((o for o in spec.options if o.lower() == value.lower()), None)
            if match is None:
                raise ValueError(f"{canonical}: '{value}' is not one of {', '.join(spec.options)}")
            record[canonical] = match
    return record


@dataclass
class ValidationResult:
    valid: pd.DataFrame
    errors: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def n_invalid_rows(self) -> int:
        return 0 if self.errors.empty else self.errors["row"].nunique()


def validate_frame(df: pd.DataFrame) -> ValidationResult:
    """Coerce types and check values per cell; return valid rows and a per-cell error list.

    Row numbers in the errors are 1-based positions in the uploaded file.
    """
    data = df.copy().reset_index(drop=True)
    problems: list[dict[str, Any]] = []

    for name in NUMERIC_COLUMNS:
        raw = data[name]
        text = raw.astype("string").str.strip()
        # The IBM file has blank Total Charges for brand-new customers: treat them as 0.
        blank = text.isna() | text.eq("")
        numbers = pd.to_numeric(text.mask(blank, "0"), errors="coerce")
        for idx in data.index[numbers.isna()]:
            problems.append({"row": idx + 1, "column": name, "value": raw[idx], "problem": "not a number"})
        for idx in data.index[numbers < 0]:
            problems.append({"row": idx + 1, "column": name, "value": raw[idx], "problem": "negative"})
        data[name] = numbers

    for spec in FIELDS:
        if spec.kind != "category":
            continue
        values = data[spec.name].astype("string").str.strip()
        lookup = {option.lower(): option for option in spec.options}
        mapped = values.str.lower().map(lookup)
        for idx in data.index[mapped.isna()]:
            problems.append(
                {
                    "row": idx + 1,
                    "column": spec.name,
                    "value": data.at[idx, spec.name],
                    "problem": f"expected one of: {', '.join(spec.options)}",
                }
            )
        data[spec.name] = mapped

    if "CLTV" in data.columns:
        data["CLTV"] = pd.to_numeric(data["CLTV"], errors="coerce")

    errors = pd.DataFrame(problems, columns=["row", "column", "value", "problem"])
    bad_rows = set(errors["row"] - 1) if not errors.empty else set()
    data["_source_row"] = data.index + 1
    valid = data.drop(index=sorted(bad_rows))
    return ValidationResult(valid=valid.reset_index(drop=True), errors=errors)


def detect_label(df: pd.DataFrame) -> tuple[str | None, pd.Series | None]:
    """Find an actual-churn column (0/1 or Yes/No) for accuracy checks."""
    for name in LABEL_CANDIDATES:
        if name not in df.columns:
            continue
        values = df[name].astype("string").str.strip().str.lower()
        mapped = values.map({"1": 1, "0": 0, "yes": 1, "no": 0, "true": 1, "false": 0, "1.0": 1, "0.0": 0})
        if mapped.notna().all():
            return name, mapped.astype(int)
    return None, None


def to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """API payload: the required columns plus CLTV when present."""
    columns = list(REQUIRED_COLUMNS) + (["CLTV"] if "CLTV" in df.columns else [])
    records = df[columns].to_dict(orient="records")
    for record in records:
        if "CLTV" in record and pd.isna(record["CLTV"]):
            record.pop("CLTV")
    return records
