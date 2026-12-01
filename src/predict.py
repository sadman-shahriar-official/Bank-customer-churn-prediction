"""Predict churn for a single customer using the trained model.

Run from the project root:

    python -m src.predict

The example customer below is only a demonstration of the input
format. Replace the values with any customer's details to get
their churn probability.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import MODEL_PATH  # noqa: E402
from preprocessing import add_features  # noqa: E402

EXAMPLE_CUSTOMER = {
    "CreditScore": 600,
    "Geography": "Germany",
    "Gender": "Female",
    "Age": 45,
    "Tenure": 3,
    "Balance": 120000.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 0,
    "EstimatedSalary": 90000.0,
}


def predict_churn(customer):
    """Return the churn probability for one customer dictionary."""
    model = joblib.load(MODEL_PATH)
    df = add_features(pd.DataFrame([customer]))
    probability = float(model.predict_proba(df)[0, 1])
    return probability


def risk_band(probability):
    """Turn a probability into a plain-language risk band."""
    if probability >= 0.7:
        return "High"
    if probability >= 0.4:
        return "Medium"
    return "Low"


if __name__ == "__main__":
    probability = predict_churn(EXAMPLE_CUSTOMER)
    print(f"Churn probability: {probability:.2%}")
    print(f"Risk band: {risk_band(probability)}")
