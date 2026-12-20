
# Customer Churn Prediction & Retention Optimisation

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost-orange)
![Tests](https://img.shields.io/badge/Tests-8%20Passed-brightgreen)
![Status](https://img.shields.io/badge/Status-Completed-success)

## Project Overview

An end-to-end machine learning project for predicting telecom customer churn and optimising customer retention strategies.

The project combines exploratory data analysis, feature engineering, machine learning, hyperparameter optimisation and business-oriented decision-making to identify customers at risk of leaving.

Instead of relying exclusively on prediction accuracy, the project incorporates a profit-based classification threshold to support cost-effective customer retention campaigns.

## Project Objectives

- Identify customers with a high probability of churn.
- Understand the key factors influencing customer churn.
- Compare multiple machine learning algorithms.
- Optimise XGBoost through hyperparameter tuning.
- Address class imbalance using model-specific weighting.
- Select a classification threshold based on simulated profitability.
- Develop a reusable batch prediction pipeline.
- Validate the implementation through automated unit testing.

## Dataset

The project uses the publicly available IBM Telco Customer Churn sample dataset.

| Attribute | Description |
|---|---|
| Dataset provider | IBM |
| Customer records | 7,043 |
| Target variable | Churn |
| Churn rate | Approximately 26.5% |
| Problem type | Binary classification |
| Training records | 5,634 |
| Testing records | 1,409 |

Dataset source:

https://github.com/IBM/telco-customer-churn-on-icp4d

The dataset represents a fictional telecommunications business and is used for educational and portfolio purposes.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | pandas, NumPy |
| Machine Learning | scikit-learn, XGBoost |
| Data Visualisation | Matplotlib |
| Model Persistence | Joblib |
| Testing | pytest |
| Version Control | Git, GitHub |
| Development Environment | Visual Studio Code |

## Machine Learning Workflow

```mermaid
flowchart TD
    A[IBM Telco Dataset] --> B[Data Cleaning]
    B --> C[Exploratory Data Analysis]
    B --> D[Train-Test Split]
    D --> E[Preprocessing and Feature Engineering]
    E --> F[Cross-Validation]
    F --> G[Model Comparison]
    G --> H[XGBoost Hyperparameter Tuning]
    H --> I[Out-of-Fold Predictions]
    I --> J[Profit-Based Threshold Selection]
    J --> K[Held-Out Test Evaluation]
    K --> L[Saved Model Pipeline]
    L --> M[Batch Customer Prediction]
    M --> N[Retention Recommendations]
```

## Exploratory Data Analysis

The exploratory analysis investigates relationships between customer characteristics, subscription behaviour and churn.

Key observations include:

- Customers with month-to-month contracts have higher churn rates.
- Customers with shorter tenure are more likely to leave.
- Customers who churn have a median tenure of approximately 10 months.
- Customers who remain have a median tenure of approximately 38 months.
- Fibre optic subscriptions and electronic check payments are associated with higher churn rates.
- Security and technical support subscriptions are associated with lower churn rates.

These observations represent statistical associations and should not be interpreted as causal relationships.

## Data Preprocessing

The preprocessing pipeline includes:

- Missing-value handling.
- Numerical and categorical feature processing.
- Conversion of TotalCharges into numerical values.
- Handling of 11 blank TotalCharges entries.
- Categorical feature encoding.
- Model-specific class imbalance handling.
- Consistent preprocessing during training and inference.

Preprocessing and feature engineering are integrated into a scikit-learn pipeline to reduce the risk of data leakage.

## Feature Engineering

The project includes a custom feature engineering transformer named `ChurnFeatures`.

| Feature | Description |
|---|---|
| charge_increase | Current charges relative to historical average charges |
| n_services | Number of subscribed services |
| contract_months | Numerical representation of contract duration |
| is_auto_pay | Automatic payment indicator |
| has_family | Family-related customer characteristics |
| has_support_bundle | Security and technical support indicator |
| tenure_bucket | Categorised customer tenure |

These features provide additional representations of customer behaviour and subscription characteristics.

## Machine Learning Models

The following models are evaluated:

1. Baseline classifier
2. Logistic Regression
3. Random Forest
4. Default XGBoost
5. Hyperparameter-tuned XGBoost

### Model Evaluation Strategy

- 80% training and 20% testing split.
- Five-fold stratified cross-validation.
- Precision-recall performance as the tuning objective.
- Randomised hyperparameter search.
- Class weighting for imbalanced classification.
- Out-of-fold predictions for threshold optimisation.
- Independent held-out test evaluation.

## Model Performance

The following results were obtained during the local training run.

| Model | CV ROC-AUC | CV PR-AUC |
|---|---:|---:|
| Baseline | 0.500 | 0.265 |
| Logistic Regression | 0.847 | 0.660 |
| Random Forest | 0.844 | 0.657 |
| XGBoost (Default) | 0.842 | 0.657 |
| XGBoost (Tuned) | **0.850** | **0.669** |

### Best Performing Model

**Hyperparameter-tuned XGBoost**

| Metric | Result |
|---|---:|
| Cross-validation ROC-AUC | 0.850 |
| Cross-validation PR-AUC | 0.669 |
| Cross-validation folds | 5 |
| Hyperparameter candidates | 40 |
| Selected retention threshold | 0.37 |
| Unit tests passed | 8/8 |

The tuned XGBoost model achieved the highest cross-validation scores among the evaluated models.

However, its improvement over Logistic Regression is relatively small. Logistic Regression remains a reasonable alternative when interpretability and model simplicity are important.

Final held-out test metrics and campaign profitability should be obtained from the latest generated evaluation reports.

## Hyperparameter Optimisation

XGBoost is optimised using `RandomizedSearchCV`.

The search considers parameters related to:

- Tree depth
- Learning rate
- Number of estimators
- Row and feature sampling
- Model regularisation

The optimisation evaluates 40 candidate configurations using five-fold stratified cross-validation.

## Business-Oriented Threshold Optimisation

Traditional classification systems often use a probability threshold of 0.5.

This project instead selects a threshold based on the expected financial value of customer retention campaigns.

### Business Assumptions

| Parameter | Assumption |
|---|---:|
| Retention offer cost | $50 per contacted customer |
| Retention success probability | 30% |
| Retained customer value | 12 months of revenue |
| Selected threshold | 0.37 |

### Expected Campaign Profit

Expected campaign profit is calculated as:

```text
Expected Profit =
Expected Retained Customer Revenue
- Total Campaign Cost
```

The threshold is selected using out-of-fold training predictions rather than the held-out test set.

The objective is to balance the cost of contacting customers against the expected revenue preserved through successful retention.

### Business Applications

- Customer retention prioritisation.
- Targeted marketing campaigns.
- Customer relationship management.
- Retention budget allocation.
- Revenue preservation analysis.

All profitability results are simulations based on predefined assumptions. They do not represent actual financial outcomes or proven causal effects of retention offers.

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│
├── models/
│
├── reports/
│   ├── figures/
│   ├── eda_summary.md
│   ├── model_report.md
│   └── metrics.json
│
├── src/
│   └── churn/
│       ├── config.py
│       ├── data.py
│       ├── features.py
│       ├── eda.py
│       ├── business.py
│       ├── train.py
│       └── predict.py
│
├── tests/
│   ├── fixtures/
│   └── test_churn.py
│
├── .gitignore
├── Makefile
├── pyproject.toml
├── requirements.txt
└── README.md
```

The models directory and downloaded datasets may be generated locally during execution and are not necessarily included in the repository.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rohanparmar27/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

If PowerShell prevents activation, the execution policy can be changed for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

On macOS, XGBoost may require OpenMP:

```bash
brew install libomp
```

## Running the Project

### Windows PowerShell

Configure the Python module path:

```powershell
$env:PYTHONPATH = "src"
```

Run exploratory data analysis:

```powershell
python -m churn.eda
```

Train and optimise the machine learning models:

```powershell
python -m churn.train --n-iter 40
```

Generate customer predictions:

```powershell
python -m churn.predict tests/fixtures/sample.csv -o predictions.csv
```

Execute automated tests:

```powershell
python -m pytest -q
```

### Linux or macOS

```bash
make install
make eda
make train
make predict
make test
```

## Customer Prediction

The trained model supports batch predictions for customer records supplied through a CSV file.

The input file must contain the required customer features. The Churn target column is optional during prediction.

Example using Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m churn.predict my_customers.csv -o predictions.csv
```

### Prediction Output

| Column | Description |
|---|---|
| churn_probability | Estimated probability of customer churn |
| risk_tier | Customer risk category |
| send_retention_offer | Retention campaign recommendation |

The output can support customer prioritisation and simulated retention decisions.

## Automated Testing

The project includes automated unit tests using pytest.

Latest local test result:

```text
8 passed in 10.65s
```

The implementation has been tested locally, including fixes for pandas data-type compatibility.

## Reports and Visualisations

The project generates analytical reports and visualisations during execution.

- [Exploratory Data Analysis](reports/eda_summary.md)
- [Model Evaluation Report](reports/model_report.md)
- [Evaluation Metrics](reports/metrics.json)
- [Generated Visualisations](reports/figures/)

Regenerate these reports by running the EDA and model training commands.

## Project Limitations

- The dataset represents a sample telecommunications business.
- Model performance may differ on real-world customer data.
- Retention success rates and campaign costs are assumed.
- Simulated profitability does not guarantee real business profitability.
- Customer churn predictions do not establish causal relationships.
- Probability calibration and external validation require further investigation.
- The model is not currently deployed as a production service.

## Future Improvements

- Interactive Streamlit dashboard.
- SHAP-based model explainability.
- Customer-level prediction explanations.
- Probability calibration.
- FastAPI prediction service.
- Docker containerisation.
- GitHub Actions CI/CD pipeline.
- Model performance and data drift monitoring.
- Survival analysis for time-to-churn prediction.
- Validation using additional datasets.

## Development and AI Assistance

This project was created as a personal machine learning portfolio project using AI-assisted software development.

Generative AI tools were used to generate and assist with the initial source code, machine learning implementation and documentation.

My hands-on contributions include:

- Python environment configuration.
- Dependency installation and management.
- Execution of the exploratory data analysis pipeline.
- Model training and hyperparameter optimisation.
- Debugging and pandas compatibility improvements.
- Automated unit test execution and validation.
- Git version control and GitHub repository management.
- Review and interpretation of model evaluation results.

The project is presented as an AI-assisted learning and portfolio project rather than a claim of exclusive manual authorship of the entire codebase.

## Dataset Attribution and Third-Party Software

The original IBM Telco Customer Churn sample dataset is credited to IBM.

Source repository:

https://github.com/IBM/telco-customer-churn-on-icp4d

The IBM source repository identifies its code licence as Apache License 2.0. Dataset redistribution may be subject to separate conditions.

Third-party Python libraries remain subject to their respective licences.

This project is not affiliated with, sponsored by or endorsed by IBM.

No ownership is claimed over the original dataset or third-party software.

## Usage and Licensing

This repository is intended for educational, research and portfolio purposes.

No separate open-source licence has currently been granted for this repository.

Any third-party materials remain subject to their applicable licences and usage conditions.

## Author and Project Maintainer

**Rohankumar Rajendralal Parmar**

Computer Science | Artificial Intelligence | Machine Learning

- GitHub: https://github.com/rohanparmar27
- Portfolio: https://rohanparmar27.github.io/

---

If you find this project useful, feel free to explore the repository and provide feedback.
