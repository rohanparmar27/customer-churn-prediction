from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")
DATA_PATH = DATA_DIR / "telco_churn.csv"

ID_COL = "customerID"
TARGET = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Business assumptions used to choose the decision threshold.
# Tune these to your own economics; the threshold is re-derived from them.
OFFER_COST = 50.0             # cost of one retention offer (discount, call-centre time), USD
OFFER_SUCCESS_RATE = 0.30     # share of true churners the offer keeps
RETENTION_HORIZON_MONTHS = 12 # revenue saved per retained customer = monthly charge x horizon
