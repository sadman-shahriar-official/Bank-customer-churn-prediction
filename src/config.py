"""Project configuration.

All paths are relative to the project root, so the project can be run
from any location by pointing it at its own folder. Change only the
values in this file to change the experiment setup.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Churn_Modelling.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_model.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
AT_RISK_PATH = PROJECT_ROOT / "reports" / "at_risk_customers.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

TARGET = "Exited"

# Columns that identify a customer rather than describe them. They carry
# no information about why a customer leaves, so they are dropped before
# modelling.
ID_COLUMNS = ["RowNumber", "CustomerId", "Surname"]

CATEGORICAL_FEATURES = ["Geography", "Gender"]
NUMERIC_FEATURES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

# Cost assumptions for the threshold analysis in train.py. These are
# illustrative business assumptions, not values found in the dataset:
# contacting a customer costs $50, and retaining a customer who would
# otherwise have left is worth $500.
CONTACT_COST_USD = 50
RETAINED_VALUE_USD = 500
