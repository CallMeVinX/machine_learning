"""Data loading, stratified splitting, and leakage-free preprocessing pipeline."""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

RANDOM_STATE = 42
TARGET_COL = "Loan_Approval_Status"
COLS_DROP = ["Applicant_ID", TARGET_COL]
TOP4_COLS = ["Age", "Annual_Income", "Credit_Score", "Loan_Amount_Requested"]


def load_raw_data(data_path: str = "../data/raw/Loan Dataset.csv") -> pd.DataFrame:
    """Memuat dataset mentah dari data/raw/."""
    return pd.read_csv(data_path)


def build_preprocessor(X_df: pd.DataFrame):
    """Membangun ColumnTransformer terisolasi (mencegah preprocessing leakage)."""
    num_c = X_df.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    cat_c = X_df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[("num", num_tf, num_c), ("cat", cat_tf, cat_c)],
        remainder="drop",
    )
    return preprocessor, num_c, cat_c


def stratified_holdout_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.20, random_state: int = RANDOM_STATE):
    """Stratified 80:20 split dengan X_test_LOCKED dikunci hingga evaluasi final."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
