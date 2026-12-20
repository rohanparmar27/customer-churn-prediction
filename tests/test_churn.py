"""Tests for cleaning, features, business logic and the end-to-end pipeline.

Uses a 300-row sample of the real dataset, with no download needed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from churn import business
from churn.data import clean, load
from churn.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, ChurnFeatures, make_pipeline
from churn.predict import score

SAMPLE = Path(__file__).parent / "fixtures" / "sample.csv"


@pytest.fixture(scope="module")
def xy():
    return load(SAMPLE)


def test_clean_fixes_types_and_target():
    raw = pd.read_csv(SAMPLE)
    raw["TotalCharges"] = raw["TotalCharges"].astype(object)
    raw.loc[0, "tenure"] = 0
    raw.loc[0, "TotalCharges"] = " "
    df = clean(raw)
    assert df["TotalCharges"].dtype == float
    assert df["TotalCharges"].isna().sum() == 0
    assert df.iloc[0]["TotalCharges"] == 0.0
    assert set(df["Churn"].unique()) <= {0, 1}
    assert df.index.name == "customerID"


def test_clean_works_without_target():
    df = clean(pd.read_csv(SAMPLE).drop(columns=["Churn"]))
    assert "Churn" not in df


def test_engineered_features_values():
    row = pd.DataFrame([{
        "tenure": 10, "TotalCharges": 500.0, "MonthlyCharges": 70.0, "Contract": "One year",
        "PaymentMethod": "Credit card (automatic)", "Partner": "No", "Dependents": "Yes",
        "InternetService": "Fiber optic", "PhoneService": "Yes", "MultipleLines": "No",
        "OnlineSecurity": "Yes", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "Yes",
        "StreamingTV": "Yes", "StreamingMovies": "No",
    }])
    f = ChurnFeatures().transform(row).iloc[0]
    assert f.avg_monthly_spend == 50.0
    assert f.charge_increase == 20.0          # bill went up from 50 to 70
    assert f.n_services == 5                  # phone, security, support, TV + internet
    assert f.contract_months == 12
    assert f.is_auto_pay == 1 and f.has_family == 1 and f.has_support_bundle == 1
    assert f.streams_everything == 0
    assert f.tenure_bucket == "7-12m"


def test_features_do_not_mutate_input_and_cover_columns(xy):
    X, _ = xy
    before = X.copy()
    out = ChurnFeatures().transform(X)
    pd.testing.assert_frame_equal(X, before)
    assert set(NUMERIC_FEATURES + CATEGORICAL_FEATURES) <= set(out.columns)
    assert out[NUMERIC_FEATURES].isna().sum().sum() == 0


def test_pipeline_fits_and_handles_unseen_category(xy):
    X, y = xy
    pipe = make_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)
    X_new = X.head(5).copy()
    X_new["PaymentMethod"] = "Crypto"         # never seen in training
    proba = pipe.predict_proba(X_new)[:, 1]
    assert proba.shape == (5,) and np.all((proba >= 0) & (proba <= 1))


def test_campaign_profit_arithmetic():
    y = [1, 0, 1, 0]
    proba = [0.9, 0.8, 0.2, 0.1]
    mc = [100, 100, 100, 100]
    # threshold 0.5 targets the first two: one churner saved with p=0.3 -> 0.3*100*12 = 360, minus 2 offers
    assert business.campaign_profit(y, proba, mc, 0.5, offer_cost=50, success_rate=0.3, horizon=12) == 360 - 100
    assert business.campaign_profit(y, proba, mc, 0.95) == 0.0


def test_best_threshold_prefers_targeting_only_churners():
    y = np.array([1] * 10 + [0] * 90)
    proba = np.r_[np.full(10, 0.8), np.full(90, 0.3)]
    t, curve = business.best_threshold(y, proba, np.full(100, 80.0))
    assert 0.3 < t <= 0.8
    assert len(curve) > 50


def test_score_output(xy):
    X, y = xy
    pipe = make_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)
    bundle = {"pipeline": pipe, "threshold": 0.4, "features": list(X.columns)}
    out = score(pd.read_csv(SAMPLE), bundle)
    assert len(out) == len(X)
    assert set(out["risk_tier"].astype(str)) <= {"low", "medium", "high"}
    assert (out["send_retention_offer"] == (out["churn_probability"] >= 0.4)).all()
