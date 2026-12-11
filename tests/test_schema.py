"""Schema tests: validate data structure and types with pandera."""
# ruff: noqa: E402
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pandera.pandas as pa
import pytest
from pandera.pandas import Column, DataFrameSchema

_INTERIM_SCHEMA = DataFrameSchema(
    {
        "CustomerID": Column(str),
        "Tenure Months": Column(int, pa.Check.ge(0)),
        "Monthly Charges": Column(float, pa.Check.ge(0)),
        "Total Charges": Column(float, pa.Check.ge(0)),
        "Churn Value": Column(int, pa.Check.isin([0, 1])),
        "CLTV": Column(int, pa.Check.ge(0)),
    },
    coerce=True,
)


_INTERIM_PATH = Path(__file__).resolve().parents[1] / "data" / "interim" / "telecom_clean.csv"

# The raw data is not versioned in git (no DVC yet), so CI has no interim file.
requires_interim = pytest.mark.skipif(
    not _INTERIM_PATH.exists(),
    reason="data/interim/telecom_clean.csv not found; run `make data` first",
)


@requires_interim
def test_interim_schema():
    df = pd.read_csv(_INTERIM_PATH)
    _INTERIM_SCHEMA.validate(df)


@requires_interim
def test_no_nulls_interim():
    df = pd.read_csv(_INTERIM_PATH)
    assert df.isnull().sum().sum() == 0, "Interim data contains nulls"
