"""Row-wise deterministic domain feature engineering (9 fitur awal + 2 fitur M3)."""

import numpy as np
import pandas as pd

EPS = 1e-6

NEW_FEATURES_M1 = [
    "Debt_to_Income_Ratio",
    "Loan_to_Income_Ratio",
    "Expense_to_Income_Ratio",
    "Monthly_Disposable_Income",
    "Estimated_Monthly_Installment",
    "Installment_to_Income_Ratio",
    "Is_Financial_Deficit",
    "Debt_Utilization_Ratio",
    "Credit_Risk_Factor",
]

NEW_FEATURES_M3 = NEW_FEATURES_M1 + [
    "Total_Monthly_Obligation_Ratio",
    "Is_Employment_Anomaly",
]


def add_initial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan 9 fitur rasio finansial deterministik (termasuk rumus anuitas EMI)."""
    df_fe = df.copy()
    df_fe["Debt_to_Income_Ratio"] = df_fe["Outstanding_Debt"] / np.maximum(df_fe["Annual_Income"], EPS)
    df_fe["Loan_to_Income_Ratio"] = df_fe["Loan_Amount_Requested"] / np.maximum(df_fe["Annual_Income"], EPS)
    df_fe["Expense_to_Income_Ratio"] = (df_fe["Monthly_Expenses"] * 12.0) / np.maximum(df_fe["Annual_Income"], EPS)
    df_fe["Monthly_Disposable_Income"] = (df_fe["Annual_Income"] / 12.0) - df_fe["Monthly_Expenses"]

    r_monthly = (df_fe["Interest_Rate"] / 100.0) / 12.0
    n_months = df_fe["Loan_Term"]
    df_fe["Estimated_Monthly_Installment"] = np.where(
        r_monthly > 0,
        df_fe["Loan_Amount_Requested"]
        * (r_monthly * np.power(1.0 + r_monthly, n_months))
        / (np.power(1.0 + r_monthly, n_months) - 1.0),
        df_fe["Loan_Amount_Requested"] / np.maximum(n_months, 1.0),
    )

    df_fe["Installment_to_Income_Ratio"] = (df_fe["Estimated_Monthly_Installment"] * 12.0) / np.maximum(df_fe["Annual_Income"], EPS)
    df_fe["Is_Financial_Deficit"] = ((df_fe["Monthly_Expenses"] * 12.0) > df_fe["Annual_Income"]).astype(int)
    df_fe["Debt_Utilization_Ratio"] = df_fe["Outstanding_Debt"] / np.maximum(df_fe["Total_Existing_Loan_Amount"], 1.0)
    df_fe["Credit_Risk_Factor"] = df_fe["Default_Risk"] * (1000.0 - df_fe["Credit_Score"])
    return df_fe


def add_m3_features(df_fe: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan 2 fitur berbasis temuan Error Analysis Milestone 3."""
    df_m3 = df_fe.copy()
    df_m3["Total_Monthly_Obligation_Ratio"] = (
        df_m3["Monthly_Expenses"] + df_m3["Estimated_Monthly_Installment"]
    ) / np.maximum(df_m3["Annual_Income"] / 12.0, EPS)
    df_m3["Is_Employment_Anomaly"] = (
        (df_m3["Employment_Status"] == "Unemployed")
        & (df_m3["Occupation_Type"].isin(["Salaried", "Professional", "Business"]))
    ).astype(int)
    return df_m3
