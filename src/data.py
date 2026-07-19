from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN


def load_telco_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["churn_label"] = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})

    if df["churn_label"].isna().any():
        unknown = sorted(df.loc[df["churn_label"].isna(), TARGET_COLUMN].dropna().unique())
        raise ValueError(f"Unexpected churn labels: {unknown}")

    return df


def data_quality_summary(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df[ID_COLUMN].duplicated().sum()),
        "missing_values": {key: int(value) for key, value in df.isna().sum().items() if value > 0},
        "churn_rate": float(df["churn_label"].mean()),
    }


def modeling_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURE_COLUMNS].copy(), df["churn_label"].copy()


def save_cleaned_data(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

