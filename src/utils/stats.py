"""Utility functions for statistical analysis."""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.outliers_influence import variance_inflation_factor


def calculate_vif(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """
    Compute the VIF (Variance Inflation Factor) for numeric variables.

    Returns a DataFrame with the VIF per variable, sorted in descending order.
    """
    X = df[features].dropna()
    vif_df = pd.DataFrame()
    vif_df["variable"] = X.columns
    vif_df["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return vif_df.sort_values("VIF", ascending=False).reset_index(drop=True)


def classify_vif(vif_df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify the degree of multicollinearity from the VIF:
    - VIF < 5       : Low
    - 5 <= VIF < 10 : Moderate
    - VIF >= 10     : High
    """
    conditions = [
        vif_df["VIF"] < 5,
        (vif_df["VIF"] >= 5) & (vif_df["VIF"] < 10),
        vif_df["VIF"] >= 10,
    ]
    choices = [
        "Low multicollinearity",
        "Moderate multicollinearity",
        "High multicollinearity",
    ]
    vif_df = vif_df.copy()
    vif_df["classification"] = np.select(conditions, choices, default="Undefined")
    return vif_df


def cramers_v(confusion_matrix: pd.DataFrame) -> float:
    """Compute Cramér's V to measure association between categorical variables."""
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    r, k = confusion_matrix.shape
    return np.sqrt(chi2 / (n * (min(k - 1, r - 1))))


def chi2_analysis(
    df: pd.DataFrame, cat_vars: list, target: str, alpha: float = 0.05
) -> pd.DataFrame:
    """
    Run a Chi-square test + Cramér's V for categorical variables.

    Returns a DataFrame with significance, association strength and an insight
    per variable.
    """
    results = []

    for var in cat_vars:
        contingency_table = pd.crosstab(df[var], df[target])
        chi2, p, dof, _ = chi2_contingency(contingency_table)
        v = cramers_v(contingency_table)

        significance = "Significant" if p < alpha else "Not significant"

        if v < 0.1:
            strength = "Very weak"
        elif v < 0.3:
            strength = "Weak"
        elif v < 0.5:
            strength = "Moderate"
        else:
            strength = "Strong"

        if significance == "Significant" and v >= 0.3:
            insight = "Good predictive variable"
        elif significance == "Significant":
            insight = "Relationship exists, but weak"
        else:
            insight = "No evidence of association"

        results.append(
            {
                "Variable": var,
                "Chi2": chi2,
                "p_value": p,
                "Cramer_V": v,
                "Significance": significance,
                "Association_Strength": strength,
                "Insight": insight,
            }
        )

    return (
        pd.DataFrame(results)
        .sort_values(by=["Cramer_V", "p_value"], ascending=[False, True])
        .reset_index(drop=True)
    )


class IVAnalysis:
    """
    Compute Information Value (IV) and Weight of Evidence (WOE) for predictors.

    Parameters
    ----------
    df : pd.DataFrame
    target : str — name of the target column (binary: 0/1)
    nbins : int — number of bins for numeric variables
    convention : str — 'event_over_nonevent' or 'good_over_bad'
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target: str,
        nbins: int = 10,
        convention: str = "event_over_nonevent",
    ):
        if convention not in ["event_over_nonevent", "good_over_bad"]:
            raise ValueError(
                "convention must be 'event_over_nonevent' or 'good_over_bad'"
            )

        self.df_original = df.copy()
        self.target = target
        self.nbins = nbins
        self.convention = convention
        self.df = self._prepare_variables()
        self.df_tabs_iv = pd.DataFrame()

        for var in self.df.drop(columns=[self.target]).columns:
            try:
                self._build_bivariate_table(var)
            except Exception as e:
                print(f"[WARNING] Variable '{var}' skipped: {e}")

        if not self.df_tabs_iv.empty:
            self.df_tabs_iv = self.df_tabs_iv.drop_duplicates(
                subset=["Variable", "Var_Range"], keep="last"
            )

    def _prepare_variables(self) -> pd.DataFrame:
        df = self.df_original.copy()
        df_num = df.select_dtypes(include=["int32", "int64", "float64"]).drop(
            columns=[self.target], errors="ignore"
        )
        for col in df_num.columns:
            try:
                df[col] = pd.qcut(df[col], q=self.nbins, duplicates="drop")
            except Exception:
                pass
        return df

    def _build_bivariate_table(self, var: str):
        df_aux = self.df[[var, self.target]].copy()
        table = pd.crosstab(df_aux[var], df_aux[self.target])

        for cls in [0, 1]:
            if cls not in table.columns:
                table[cls] = 0

        table = table.rename(columns={0: "NonEvent", 1: "Event"}).reset_index()
        table["Total"] = table["NonEvent"] + table["Event"]

        total_event = table["Event"].sum()
        total_nonevent = table["NonEvent"].sum()

        eps = 1e-6
        table["Dist_Event"] = (
            table["Event"] / total_event if total_event > 0 else 0
        ).replace(0, eps)
        table["Dist_NonEvent"] = (
            table["NonEvent"] / total_nonevent if total_nonevent > 0 else 0
        ).replace(0, eps)

        if self.convention == "event_over_nonevent":
            table["WOE"] = np.log(table["Dist_Event"] / table["Dist_NonEvent"])
            table["IV"] = (table["Dist_Event"] - table["Dist_NonEvent"]) * table["WOE"]
        else:
            table["WOE"] = np.log(table["Dist_NonEvent"] / table["Dist_Event"])
            table["IV"] = (table["Dist_NonEvent"] - table["Dist_Event"]) * table["WOE"]
        table["Variable"] = var
        table = table.rename(columns={var: "Var_Range"})
        self.df_tabs_iv = pd.concat([self.df_tabs_iv, table], axis=0)

    def get_iv_list(self) -> pd.DataFrame:
        """Return the total IV per variable with its predictive-power class."""
        if self.df_tabs_iv.empty:
            raise ValueError("No IV table was generated.")

        def classify_iv(iv):
            if iv < 0.02:
                return "Useless"
            elif iv < 0.1:
                return "Weak"
            elif iv < 0.3:
                return "Medium"
            elif iv < 0.5:
                return "Strong"
            return "Very strong (check for possible overfitting)"

        iv_list = (
            self.df_tabs_iv.groupby("Variable")["IV"]
            .sum()
            .sort_values(ascending=False)
            .round(3)
            .reset_index()
        )
        iv_list["Predictive_Power"] = iv_list["IV"].apply(classify_iv)
        return iv_list

    def get_bivariate(self, var: str = None) -> pd.DataFrame:
        """Return the detailed WOE/IV table. If var=None, return all of them."""
        if self.df_tabs_iv.empty:
            raise ValueError("No table available.")
        if var is None:
            return self.df_tabs_iv
        return self.df_tabs_iv[self.df_tabs_iv["Variable"] == var]
