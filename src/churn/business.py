"""Turn churn probabilities into a business decision: whom to send a retention offer."""

from __future__ import annotations

import numpy as np

from churn.config import OFFER_COST, OFFER_SUCCESS_RATE, RETENTION_HORIZON_MONTHS


def campaign_profit(y_true, proba, monthly_charges, threshold: float,
                    offer_cost: float = OFFER_COST, success_rate: float = OFFER_SUCCESS_RATE,
                    horizon: int = RETENTION_HORIZON_MONTHS) -> float:
    """Net value of offering a discount to everyone with proba >= threshold.

    Each targeted churner is saved with probability `success_rate`, which keeps
    `monthly_charges * horizon` of revenue. Every offer costs `offer_cost`,
    whether the customer would have churned or not.
    """
    y_true, proba, mc = map(np.asarray, (y_true, proba, monthly_charges))
    targeted = proba >= threshold
    saved_value = (success_rate * mc * horizon * (y_true == 1) * targeted).sum()
    return float(saved_value - offer_cost * targeted.sum())


def best_threshold(y_true, proba, monthly_charges, grid=None) -> tuple[float, list]:
    """Threshold that maximises campaign profit, plus the full curve for plotting."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else grid
    curve = [(float(t), campaign_profit(y_true, proba, monthly_charges, t)) for t in grid]
    best = max(curve, key=lambda p: p[1])[0]
    return best, curve
