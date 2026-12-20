"""Exploratory data analysis: figures plus a short markdown summary.

    python -m churn.eda      ->  reports/figures/eda_*.png, reports/eda_summary.md
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from churn.config import FIGURES_DIR, REPORTS_DIR  # noqa: E402
from churn.data import load  # noqa: E402
from churn.features import ChurnFeatures, NUMERIC_FEATURES  # noqa: E402

STAY, CHURN = "#4C72B0", "#DD8452"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def churn_rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return (df.groupby(col, observed=True)["Churn"].agg(customers="size", churn_rate="mean")
              .sort_values("churn_rate", ascending=False))


def plot_segments(df, overall):
    cols = ["Contract", "InternetService", "PaymentMethod", "tenure_bucket"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, cols):
        rates = churn_rate_by(df, col)["churn_rate"].sort_values()
        ax.barh(rates.index.astype(str), rates.values * 100, color=CHURN)
        ax.axvline(overall * 100, color="grey", ls="--", lw=1, label=f"overall {overall:.0%}")
        for y, v in enumerate(rates.values):
            ax.text(v * 100 + 0.5, y, f"{v:.0%}", va="center", fontsize=9)
        ax.set_title(f"Churn rate by {col}")
        ax.set_xlabel("churn rate (%)")
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_churn_by_segment.png")
    plt.close(fig)


def plot_distributions(df):
    cols = ["tenure", "MonthlyCharges", "charge_increase"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, cols):
        for label, color, name in [(0, STAY, "stayed"), (1, CHURN, "churned")]:
            ax.hist(df.loc[df.Churn == label, col], bins=40, alpha=0.6, color=color, label=name, density=True)
        ax.set_title(col)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_distributions.png")
    plt.close(fig)


def plot_correlations(df):
    corr = df[NUMERIC_FEATURES + ["Churn"]].corr()["Churn"].drop("Churn").sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(corr.index, corr.values, color=[CHURN if v > 0 else STAY for v in corr.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Correlation of numeric features with churn")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlations.png")
    plt.close(fig)
    return corr


def md_table(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join([frame.index.name or ""] + list(frame.columns)) + " |"
    sep = "|" + "---|" * (len(frame.columns) + 1)
    rows = []
    for idx, r in frame.iterrows():
        cells = [f"{v:.1%}" if c == "churn_rate" else f"{v:,.0f}" if isinstance(v, (int, float)) else str(v)
                 for c, v in r.items()]
        rows.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join([head, sep, *rows])


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load()
    df = ChurnFeatures().transform(X).assign(Churn=y.values)
    overall = y.mean()

    plot_segments(df, overall)
    plot_distributions(df)
    corr = plot_correlations(df)

    lines = [
        "# EDA summary",
        "",
        f"- **Customers:** {len(df):,}, **features:** {X.shape[1]} raw + engineered",
        f"- **Churn rate:** {overall:.1%} (imbalanced: 1 churner for every {(1 - overall) / overall:.1f} who stay)",
        f"- **Data fixes:** {int((X['tenure'] == 0).sum())} brand-new customers had a blank TotalCharges, set to 0",
        f"- **Median tenure:** churned {df.loc[df.Churn == 1, 'tenure'].median():.0f} months vs "
        f"stayed {df.loc[df.Churn == 0, 'tenure'].median():.0f} months",
        f"- **Monthly charges:** churned customers pay {df.loc[df.Churn == 1, 'MonthlyCharges'].mean():.0f} vs "
        f"{df.loc[df.Churn == 0, 'MonthlyCharges'].mean():.0f} USD on average",
        "",
        "## Churn rate by segment",
    ]
    for col in ["Contract", "InternetService", "PaymentMethod", "tenure_bucket", "TechSupport"]:
        lines += ["", f"### {col}", "", md_table(churn_rate_by(df, col))]
    lines += [
        "",
        "## Strongest numeric signals (correlation with churn)",
        "",
        *[f"- `{k}`: {corr[k]:+.2f}" for k in corr.abs().sort_values(ascending=False).head(6).index],
        "",
        "![segments](figures/eda_churn_by_segment.png)",
        "![distributions](figures/eda_distributions.png)",
        "![correlations](figures/eda_correlations.png)",
    ]
    (REPORTS_DIR / "eda_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))
    print(f"Figures -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()
