# Model report

**Final model:** xgboost (tuned) (best cross-validated PR-AUC)

## Model comparison
5-fold stratified CV on the training set (mean ± std), then a single evaluation on the held-out test set.

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|
| baseline (prior) | 0.500 ± 0.000 | 0.265 ± 0.000 | 0.500 | 0.265 |
| logistic regression | 0.847 ± 0.011 | 0.660 ± 0.015 | 0.845 | 0.653 |
| random forest | 0.844 ± 0.009 | 0.657 ± 0.023 | 0.841 | 0.651 |
| xgboost (default) | 0.842 ± 0.010 | 0.657 ± 0.022 | 0.841 | 0.656 |
| xgboost (tuned) | 0.850 ± 0.011 | 0.669 ± 0.022 | 0.847 | 0.665 |

Tuned XGBoost parameters: `colsample_bytree=0.43`, `gamma=2.66`, `learning_rate=0.0109`, `max_depth=3`, `min_child_weight=2`, `n_estimators=876`, `reg_lambda=3.52`, `subsample=0.731`

## Test-set results for the final model

| Metric | Profit-optimal threshold (0.37) | Default threshold (0.50) |
|---|---|---|
| Precision | 0.467 | 0.511 |
| Recall | 0.877 | 0.797 |
| F1 | 0.610 | 0.623 |
| Campaign profit (USD) | 53,031 | 50,952 |

- ROC-AUC **0.847**, PR-AUC **0.665** (a random model scores about 0.27 PR-AUC)
- Contacting the **20% riskiest customers reaches 51% of all churners**
- Targeting everyone would earn 27,524 USD; the model earns 53,031 USD

The threshold was chosen on out-of-fold training predictions, not on the test set, so the test numbers are unbiased.

## What drives churn (permutation importance)
1. `tenure` (0.1491)
2. `Contract` (0.0985)
3. `OnlineSecurity` (0.0175)
4. `InternetService` (0.0173)
5. `TechSupport` (0.0162)
6. `TotalCharges` (0.0155)
7. `PaperlessBilling` (0.0079)
8. `MonthlyCharges` (0.0058)
9. `PaymentMethod` (0.0049)
10. `OnlineBackup` (0.0023)

![ROC and PR curves](figures/model_roc_pr.png)
![Profit curve](figures/model_profit_curve.png)
![Confusion matrix](figures/model_confusion_matrix.png)
![Feature importance](figures/model_feature_importance.png)
