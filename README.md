# Customer Churn Prediction

Predicts which telecom customers are about to leave, explains why, and turns the predictions into a **profit-optimised retention campaign**. The project covers EDA, domain feature engineering, a cross-validated comparison of four models, and a tuned XGBoost model.

**Stack:** pandas · scikit-learn · XGBoost · matplotlib
**Data:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d): 7,043 customers, 26.5% churn

## Results (held-out test set, 1,409 customers)

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|
| Baseline (predict the prior) | 0.500 | 0.265 | 0.500 | 0.265 |
| Logistic regression | 0.847 ± 0.011 | 0.660 ± 0.015 | 0.845 | 0.653 |
| Random forest | 0.844 ± 0.009 | 0.656 ± 0.025 | 0.842 | 0.652 |
| XGBoost (default) | 0.842 ± 0.010 | 0.657 ± 0.022 | 0.841 | 0.656 |
| **XGBoost (tuned)** | **0.849 ± 0.011** | **0.666 ± 0.022** | **0.847** | **0.665** |

**Business impact, at the profit-optimal threshold of 0.38:**
- The model catches **87% of churners** (recall 0.87).
- Contacting just the **riskiest 20% of customers reaches 51% of all churners**.
- Campaign profit is **$52.5k**, versus $27.5k for offering everyone a discount: almost **2× better**.

> **Honest takeaway:** tuning lifts XGBoost only slightly above a well-regularised logistic regression; the gap is within one standard deviation across folds. On this tabular dataset, most of the value comes from good features and the right threshold, not model complexity. Logistic regression would be a perfectly defensible choice if interpretability matters more.

## What drives churn

![Churn by segment](reports/figures/eda_churn_by_segment.png)

- **Contract:** month-to-month customers churn at 43%, versus 3% on two-year contracts.
- **Tenure:** 53% of customers churn in their first 6 months; the median churner leaves at 10 months.
- **Fibre optic** (42%) and **electronic check** payers (45%) are high-risk segments.
- **Security and tech-support add-ons** protect against churn.

![Feature importance](reports/figures/model_feature_importance.png)

## Approach

1. **Clean** ([`data.py`](src/churn/data.py)): `TotalCharges` is stored as text, with blanks for 11 brand-new customers; these are fixed by rule, not dropped.
2. **Engineer features** ([`features.py`](src/churn/features.py)): `charge_increase` (current bill versus lifetime average), `n_services`, `contract_months`, `is_auto_pay`, `has_family`, `has_support_bundle`, `tenure_bucket`. These are built as a scikit-learn transformer *inside* the pipeline, so cross-validation has no leakage and prediction uses identical logic.
3. **Compare models** ([`train.py`](src/churn/train.py)): 5-fold stratified CV, scored on **PR-AUC**. With a 26% positive class, PR-AUC shows real differences that accuracy would hide. Class imbalance is handled with `class_weight` and `scale_pos_weight`, not resampling.
4. **Tune XGBoost** with `RandomizedSearchCV`: 40 candidates × 5 folds over depth, learning rate, regularisation and sampling.
5. **Choose the threshold** ([`business.py`](src/churn/business.py)): the 0.5 default ignores costs. Each retention offer costs $50 and saves 30% of the churners it reaches, worth 12 months of revenue. The threshold that maximises profit is picked on **out-of-fold training predictions**, so the test set stays untouched.
6. **Evaluate once** on the 20% held-out test set.

![Profit curve](reports/figures/model_profit_curve.png)

Full write-ups: [`reports/eda_summary.md`](reports/eda_summary.md) · [`reports/model_report.md`](reports/model_report.md) · [`reports/metrics.json`](reports/metrics.json)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
make install
make eda       # downloads the data, writes figures and the EDA summary
make train     # about 1.5 min: model comparison, tuning, threshold, report
make predict   # scores customers -> predictions.csv
make test      # 8 unit tests
```

> macOS: XGBoost needs OpenMP. Install it first:
> ```bash
> brew install libomp
> ```

Score your own file (same columns as the dataset; `Churn` is optional):
```bash
PYTHONPATH=src python -m churn.predict my_customers.csv -o predictions.csv
```

Each customer gets a `churn_probability`, a `risk_tier` (low / medium / high) and a `send_retention_offer` flag.

## Project layout
```
src/churn/config.py     paths, random seed, business assumptions
src/churn/data.py       download + cleaning
src/churn/features.py   ChurnFeatures transformer + preprocessing pipeline
src/churn/eda.py        EDA figures and summary
src/churn/business.py   campaign profit + threshold optimisation
src/churn/train.py      CV comparison, tuning, evaluation, report
src/churn/predict.py    batch scoring CLI
models/                 trained model bundle (pipeline + threshold)
reports/                EDA summary, model report, metrics.json, figures
tests/                  pytest suite on a 300-row sample
```

## Ideas to extend
- SHAP values for per-customer explanations
- Probability calibration (isotonic) before computing expected value
- Survival analysis (time-to-churn) instead of a yes/no label
- Serve the model with FastAPI and monitor drift
