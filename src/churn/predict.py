"""Score customers with the trained model.

    python -m churn.predict data/new_customers.csv -o predictions.csv

The input has the same columns as the training data. The Churn column is
optional and ignored. Output: churn probability and a risk tier per customer.
"""

from __future__ import annotations

import argparse

import joblib
import pandas as pd

from churn.config import MODELS_DIR, TARGET
from churn.data import clean


def score(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    X = clean(df).drop(columns=[TARGET], errors="ignore")[bundle["features"]]
    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    t = bundle["threshold"]
    tier = pd.cut(proba, [-0.01, t / 2, t, 1.0], labels=["low", "medium", "high"])
    return pd.DataFrame({"churn_probability": proba.round(4), "risk_tier": tier,
                         "send_retention_offer": proba >= t}, index=X.index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("-o", "--output", default="predictions.csv")
    parser.add_argument("--model", default=str(MODELS_DIR / "churn_model.joblib"))
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    out = score(pd.read_csv(args.input_csv), bundle).sort_values("churn_probability", ascending=False)
    out.to_csv(args.output)
    print(out["risk_tier"].value_counts().to_string())
    print(f"{int(out.send_retention_offer.sum())} customers flagged for a retention offer -> {args.output}")


if __name__ == "__main__":
    main()
