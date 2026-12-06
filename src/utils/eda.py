"""Utility functions for Exploratory Data Analysis (EDA)."""

import pandas as pd


def sanity_check(df: pd.DataFrame, unique_threshold: int = 20):
    """Quality summary: shape, missing values, duplicates and cardinality."""
    print("=" * 60)
    print("DATASET SANITY CHECK")
    print("=" * 60)

    print(f"\nDataset shape: {df.shape[0]} rows x {df.shape[1]} columns")

    print("\nMissing values (% per column):")
    missing_pct = (df.isnull().sum() / len(df)) * 100
    missing_pct = missing_pct.sort_values(ascending=False)
    for col, val in missing_pct.items():
        print(f"  {col}: {val:.2f}%")

    duplicated_count = df.duplicated().sum()
    pct_dup = (duplicated_count / len(df)) * 100
    print(f"\nDuplicated rows: {duplicated_count} ({pct_dup:.2f}%)")

    print(f"\nCardinality per column (threshold={unique_threshold}):")
    for col in df.columns:
        n_unique = df[col].nunique()
        flag = " [high cardinality]" if n_unique > unique_threshold else ""
        print(f"  {col}: {n_unique} unique values{flag}")


def freq_table(df: pd.DataFrame, var: str) -> pd.DataFrame:
    """
    Return a table with absolute, relative (%) and cumulative (%) frequency
    for a categorical variable.
    """
    freq_abs = df[var].value_counts(dropna=False)
    freq_rel = df[var].value_counts(normalize=True, dropna=False) * 100
    freq_cum = freq_rel.cumsum()

    return (
        pd.DataFrame(
            {
                "Absolute Frequency": freq_abs,
                "Relative Frequency (%)": freq_rel.round(2),
                "Cumulative Frequency (%)": freq_cum.round(2),
            }
        )
        .reset_index()
        .rename(columns={"index": var})
    )


def churn_rate_by_category(
    df: pd.DataFrame, variable: str, target: str = "Churn Value"
) -> pd.DataFrame:
    """
    Return the churn rate for each category of a categorical variable.
    """
    return (
        df.groupby(variable)[target]
        .agg(["count", "sum", "mean"])
        .rename(
            columns={
                "count": "Total Customers",
                "sum": "Churn Count",
                "mean": "Churn Rate",
            }
        )
        .sort_values(by="Churn Rate", ascending=False)
        .assign(**{"Churn Rate (%)": lambda x: x["Churn Rate"] * 100})
    )
