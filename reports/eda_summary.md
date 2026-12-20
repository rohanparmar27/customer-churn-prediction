# EDA summary

- **Customers:** 7,043, **features:** 19 raw + engineered
- **Churn rate:** 26.5% (imbalanced: 1 churner for every 2.8 who stay)
- **Data fixes:** 11 brand-new customers had a blank TotalCharges, set to 0
- **Median tenure:** churned 10 months vs stayed 38 months
- **Monthly charges:** churned customers pay 74 vs 61 USD on average

## Churn rate by segment

### Contract

| Contract | customers | churn_rate |
|---|---|---|
| Month-to-month | 3,875 | 42.7% |
| One year | 1,473 | 11.3% |
| Two year | 1,695 | 2.8% |

### InternetService

| InternetService | customers | churn_rate |
|---|---|---|
| Fiber optic | 3,096 | 41.9% |
| DSL | 2,421 | 19.0% |
| No | 1,526 | 7.4% |

### PaymentMethod

| PaymentMethod | customers | churn_rate |
|---|---|---|
| Electronic check | 2,365 | 45.3% |
| Mailed check | 1,612 | 19.1% |
| Bank transfer (automatic) | 1,544 | 16.7% |
| Credit card (automatic) | 1,522 | 15.2% |

### tenure_bucket

| tenure_bucket | customers | churn_rate |
|---|---|---|
| 0-6m | 1,481 | 52.9% |
| 7-12m | 705 | 35.9% |
| 13-24m | 1,024 | 28.7% |
| 25-48m | 1,594 | 20.4% |
| 49m+ | 2,239 | 9.5% |

### TechSupport

| TechSupport | customers | churn_rate |
|---|---|---|
| No | 3,473 | 41.6% |
| Yes | 2,044 | 15.2% |
| No internet service | 1,526 | 7.4% |

## Strongest numeric signals (correlation with churn)

- `contract_months`: -0.39
- `tenure`: -0.35
- `is_auto_pay`: -0.21
- `TotalCharges`: -0.20
- `MonthlyCharges`: +0.19
- `avg_monthly_spend`: +0.19

![segments](figures/eda_churn_by_segment.png)
![distributions](figures/eda_distributions.png)
![correlations](figures/eda_correlations.png)
