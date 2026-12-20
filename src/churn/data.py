"""Load and clean the IBM Telco Customer Churn dataset."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from churn.config import DATA_PATH, DATA_URL, ID_COL, TARGET


def download(path: Path = DATA_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset -> {path}")
        urllib.request.urlretrieve(DATA_URL, path)
    return path


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and known data issues. Works with or without the target column."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include=["object", "string"]):
        df[col] = df[col].str.strip()

    # TotalCharges is text, with blanks for brand-new customers (tenure = 0).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])

    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    if TARGET in df:
        df[TARGET] = (df[TARGET] == "Yes").astype(int)
    if ID_COL in df:
        df = df.drop_duplicates(ID_COL).set_index(ID_COL)
    return df


def load(path: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Return features X and binary target y (1 = churned)."""
    df = clean(pd.read_csv(path or download()))
    return df.drop(columns=[TARGET]), df[TARGET]
