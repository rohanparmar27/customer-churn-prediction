"""Feature engineering and preprocessing, packaged as scikit-learn steps.

Everything lives inside the model pipeline, so exactly the same transformations
run in cross-validation, on the test set and at prediction time, with no
leakage from validation folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
CONTRACT_MONTHS = {"Month-to-month": 1, "One year": 12, "Two year": 24}
TENURE_BINS = [-1, 6, 12, 24, 48, np.inf]
TENURE_LABELS = ["0-6m", "7-12m", "13-24m", "25-48m", "49m+"]

NUMERIC_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen",
    "avg_monthly_spend", "charge_increase", "n_services", "contract_months",
    "is_auto_pay", "has_family", "has_support_bundle", "streams_everything",
]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod", "tenure_bucket",
]


class ChurnFeatures(BaseEstimator, TransformerMixin):
    """Adds domain features. Stateless: it learns nothing from the data, so it can't leak."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        tenure_safe = X["tenure"].clip(lower=1)
        # What the customer has paid per month on average vs. what they pay now:
        # a positive gap means their bill has gone up, a classic churn trigger.
        X["avg_monthly_spend"] = X["TotalCharges"] / tenure_safe
        X["charge_increase"] = X["MonthlyCharges"] - X["avg_monthly_spend"]
        X["n_services"] = (X[SERVICE_COLS] == "Yes").sum(axis=1) + (X["InternetService"] != "No").astype(int)
        X["contract_months"] = X["Contract"].map(CONTRACT_MONTHS).fillna(1)
        X["is_auto_pay"] = X["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)
        X["has_family"] = ((X["Partner"] == "Yes") | (X["Dependents"] == "Yes")).astype(int)
        X["has_support_bundle"] = ((X["OnlineSecurity"] == "Yes") & (X["TechSupport"] == "Yes")).astype(int)
        X["streams_everything"] = ((X["StreamingTV"] == "Yes") & (X["StreamingMovies"] == "Yes")).astype(int)
        X["tenure_bucket"] = pd.cut(X["tenure"], TENURE_BINS, labels=TENURE_LABELS).astype(str)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(NUMERIC_FEATURES + CATEGORICAL_FEATURES, dtype=object)


def make_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(model, scale_numeric: bool = True) -> Pipeline:
    return Pipeline([
        ("features", ChurnFeatures()),
        ("preprocess", make_preprocessor(scale_numeric)),
        ("model", model),
    ])
