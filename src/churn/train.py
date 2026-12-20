"""Train, compare, tune and evaluate churn models.

    python -m churn.train [--n-iter 40]

1. Hold out 20% as a test set that nothing touches until the very end.
2. Compare a baseline, logistic regression, random forest and XGBoost with
   5-fold stratified cross-validation on the training set.
3. Tune XGBoost with randomized search (scored on PR-AUC, which suits an
   imbalanced target better than accuracy).
4. Pick the model with the best CV PR-AUC, then choose its decision threshold
   from out-of-fold predictions by maximising retention-campaign profit.
5. Evaluate once on the test set and save the model, metrics, figures and report.
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import loguniform, randint, uniform  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, confusion_matrix,  # noqa: E402
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict,  # noqa: E402
                                     cross_validate, train_test_split)
from xgboost import XGBClassifier  # noqa: E402

from churn import business  # noqa: E402
from churn.config import (CV_FOLDS, FIGURES_DIR, MODELS_DIR, RANDOM_STATE, REPORTS_DIR,  # noqa: E402
                          TEST_SIZE)
from churn.data import load  # noqa: E402
from churn.features import make_pipeline  # noqa: E402

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}


def candidate_models(pos_weight: float) -> dict:
    return {
        "baseline (prior)": make_pipeline(DummyClassifier(strategy="prior")),
        "logistic regression": make_pipeline(
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000)),
        "random forest": make_pipeline(
            RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=RANDOM_STATE), scale_numeric=False),
        "xgboost (default)": make_pipeline(
            XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, scale_pos_weight=pos_weight,
                          eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE), scale_numeric=False),
    }


def tune_xgboost(X, y, cv, pos_weight: float, n_iter: int):
    pipe = make_pipeline(XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE,
                                       scale_pos_weight=pos_weight), scale_numeric=False)
    space = {
        "model__n_estimators": randint(150, 900),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_depth": randint(2, 7),
        "model__min_child_weight": randint(1, 12),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.4, 0.6),
        "model__reg_lambda": loguniform(0.1, 20),
        "model__gamma": uniform(0, 3),
    }
    search = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring=SCORING, refit="pr_auc", cv=cv,
                                n_jobs=1, random_state=RANDOM_STATE, verbose=0)
    search.fit(X, y)
    return search


def evaluate(y_true, proba, threshold, monthly) -> dict:
    pred = (proba >= threshold).astype(int)
    order = np.argsort(-proba)
    top20 = order[: int(len(order) * 0.2)]
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "threshold": threshold,
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "churners_caught_in_top_20pct": float(np.asarray(y_true)[top20].sum() / np.asarray(y_true).sum()),
        "campaign_profit": business.campaign_profit(y_true, proba, monthly, threshold),
        "profit_if_target_everyone": business.campaign_profit(y_true, proba, monthly, 0.0),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_curves(test_probas: dict, y_test):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in test_probas.items():
        if name.startswith("baseline"):
            continue
        fpr, tpr, _ = roc_curve(y_test, p)
        prec, rec, _ = precision_recall_curve(y_test, p)
        a1.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, p):.3f})")
        a2.plot(rec, prec, label=f"{name} (AP {average_precision_score(y_test, p):.3f})")
    a1.plot([0, 1], [0, 1], "k--", lw=0.8)
    a2.axhline(y_test.mean(), color="k", ls="--", lw=0.8, label="no-skill")
    a1.set(title="ROC curve (test set)", xlabel="false positive rate", ylabel="true positive rate")
    a2.set(title="Precision-recall curve (test set)", xlabel="recall", ylabel="precision")
    for a in (a1, a2):
        a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_roc_pr.png")
    plt.close(fig)


def plot_profit(curve, best):
    t, p = zip(*curve)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, np.array(p) / 1000)
    ax.axvline(best, color="red", ls="--", label=f"chosen threshold {best:.2f}")
    ax.axvline(0.5, color="grey", ls=":", label="default 0.50")
    ax.set(title="Retention-campaign profit vs. threshold (out-of-fold, train set)",
           xlabel="threshold", ylabel="profit (thousand USD)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_profit_curve.png")
    plt.close(fig)


def plot_confusion(y_test, proba, threshold):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, (proba >= threshold).astype(int), ax=ax,
                                            display_labels=["stay", "churn"], colorbar=False, cmap="Blues")
    ax.set_title(f"Test set @ threshold {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_confusion_matrix.png")
    plt.close(fig)


def plot_importance(model, X_test, y_test) -> pd.Series:
    # Permutation importance on the *raw* input columns: easy to explain to the business.
    r = permutation_importance(model, X_test, y_test, scoring="average_precision", n_repeats=10,
                               random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.Series(r.importances_mean, index=X_test.columns).sort_values()
    top = imp.tail(12)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color="#4C72B0")
    ax.set(title="Permutation importance (drop in PR-AUC, test set)", xlabel="importance")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_feature_importance.png")
    plt.close(fig)
    return imp.sort_values(ascending=False)


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-iter", type=int, default=40, help="randomized-search iterations")
    args = parser.parse_args()
    t0 = time.time()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    print(f"train {len(X_train)}, test {len(X_test)}, churn rate {y.mean():.1%}")

    # 1-2. compare candidates with cross-validation
    models = candidate_models(pos_weight)
    cv_rows = []
    for name, pipe in models.items():
        s = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=1)
        cv_rows.append({"model": name, "cv_roc_auc": s["test_roc_auc"].mean(), "cv_roc_auc_std": s["test_roc_auc"].std(),
                        "cv_pr_auc": s["test_pr_auc"].mean(), "cv_pr_auc_std": s["test_pr_auc"].std()})
        print(f"  {name:22s} ROC-AUC {cv_rows[-1]['cv_roc_auc']:.3f}  PR-AUC {cv_rows[-1]['cv_pr_auc']:.3f}")

    # 3. tune XGBoost
    print(f"tuning XGBoost ({args.n_iter} candidates x {CV_FOLDS} folds)...")
    search = tune_xgboost(X_train, y_train, cv, pos_weight, args.n_iter)
    best_i = search.best_index_
    cv_rows.append({"model": "xgboost (tuned)",
                    "cv_roc_auc": search.cv_results_["mean_test_roc_auc"][best_i],
                    "cv_roc_auc_std": search.cv_results_["std_test_roc_auc"][best_i],
                    "cv_pr_auc": search.cv_results_["mean_test_pr_auc"][best_i],
                    "cv_pr_auc_std": search.cv_results_["std_test_pr_auc"][best_i]})
    models["xgboost (tuned)"] = search.best_estimator_
    print(f"  {'xgboost (tuned)':22s} ROC-AUC {cv_rows[-1]['cv_roc_auc']:.3f}  PR-AUC {cv_rows[-1]['cv_pr_auc']:.3f}")
    cv_table = pd.DataFrame(cv_rows).set_index("model")

    # 4. choose the final model and its threshold (train data only)
    final_name = cv_table.drop(index="baseline (prior)")["cv_pr_auc"].idxmax()
    final = clone(models[final_name])
    oof = cross_val_predict(final, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, curve = business.best_threshold(y_train, oof, X_train["MonthlyCharges"])
    print(f"final model: {final_name}; profit-optimal threshold {threshold:.2f}")

    # 5. fit everything on the full training set, evaluate once on the test set
    test_probas = {}
    for name, pipe in models.items():
        fitted = pipe if name == "xgboost (tuned)" else clone(pipe).fit(X_train, y_train)
        models[name] = fitted
        test_probas[name] = fitted.predict_proba(X_test)[:, 1]
    final = clone(final).fit(X_train, y_train)
    test_probas[final_name] = final.predict_proba(X_test)[:, 1]

    metrics = evaluate(y_test, test_probas[final_name], threshold, X_test["MonthlyCharges"])
    metrics_at_05 = evaluate(y_test, test_probas[final_name], 0.5, X_test["MonthlyCharges"])
    cv_table["test_roc_auc"] = [roc_auc_score(y_test, test_probas[m]) for m in cv_table.index]
    cv_table["test_pr_auc"] = [average_precision_score(y_test, test_probas[m]) for m in cv_table.index]

    plot_curves(test_probas, y_test)
    plot_profit(curve, threshold)
    plot_confusion(y_test, test_probas[final_name], threshold)
    importance = plot_importance(final, X_test, y_test)

    joblib.dump({"pipeline": final, "threshold": threshold, "model_name": final_name,
                 "features": list(X.columns)}, MODELS_DIR / "churn_model.joblib")
    out = {"final_model": final_name, "test_metrics": metrics, "test_metrics_at_0.5": metrics_at_05,
           "best_xgb_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
           "model_comparison": cv_table.round(4).reset_index().to_dict(orient="records"),
           "top_features": importance.head(10).round(4).to_dict(),
           "runtime_seconds": round(time.time() - t0, 1)}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    write_report(out, cv_table)
    print(json.dumps(out["test_metrics"], indent=2, default=float))
    print(f"done in {out['runtime_seconds']}s")


def write_report(out: dict, table: pd.DataFrame) -> None:
    m, m5 = out["test_metrics"], out["test_metrics_at_0.5"]
    rows = "\n".join(
        f"| {name} | {r.cv_roc_auc:.3f} ± {r.cv_roc_auc_std:.3f} | {r.cv_pr_auc:.3f} ± {r.cv_pr_auc_std:.3f} "
        f"| {r.test_roc_auc:.3f} | {r.test_pr_auc:.3f} |" for name, r in table.iterrows())
    feats = "\n".join(f"{i}. `{k}` ({v:.4f})" for i, (k, v) in enumerate(out["top_features"].items(), 1))
    params = ", ".join(f"`{k}={v:.3g}`" if isinstance(v, float) else f"`{k}={v}`"
                       for k, v in out["best_xgb_params"].items())
    text = f"""# Model report

**Final model:** {out['final_model']} (best cross-validated PR-AUC)

## Model comparison
5-fold stratified CV on the training set (mean ± std), then a single evaluation on the held-out test set.

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|
{rows}

Tuned XGBoost parameters: {params}

## Test-set results for the final model

| Metric | Profit-optimal threshold ({m['threshold']:.2f}) | Default threshold (0.50) |
|---|---|---|
| Precision | {m['precision']:.3f} | {m5['precision']:.3f} |
| Recall | {m['recall']:.3f} | {m5['recall']:.3f} |
| F1 | {m['f1']:.3f} | {m5['f1']:.3f} |
| Campaign profit (USD) | {m['campaign_profit']:,.0f} | {m5['campaign_profit']:,.0f} |

- ROC-AUC **{m['roc_auc']:.3f}**, PR-AUC **{m['pr_auc']:.3f}** (a random model scores about 0.27 PR-AUC)
- Contacting the **20% riskiest customers reaches {m['churners_caught_in_top_20pct']:.0%} of all churners**
- Targeting everyone would earn {m['profit_if_target_everyone']:,.0f} USD; the model earns {m['campaign_profit']:,.0f} USD

The threshold was chosen on out-of-fold training predictions, not on the test set, so the test numbers are unbiased.

## What drives churn (permutation importance)
{feats}

![ROC and PR curves](figures/model_roc_pr.png)
![Profit curve](figures/model_profit_curve.png)
![Confusion matrix](figures/model_confusion_matrix.png)
![Feature importance](figures/model_feature_importance.png)
"""
    (REPORTS_DIR / "model_report.md").write_text(text)


if __name__ == "__main__":
    main()
