"""Bank Customer Churn Prediction — interactive web app.

Run from the project root:

    streamlit run app.py

The app loads the trained XGBoost model and lets a user enter a
customer's details to see their churn probability, explore the
data, compare the models, and review the highest-risk customers.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "xgboost_model.joblib"
METRICS_PATH = Path(__file__).parent / "reports" / "metrics.json"
AT_RISK_PATH = Path(__file__).parent / "reports" / "at_risk_customers.csv"
DATA_PATH = Path(__file__).parent / "data" / "raw" / "Churn_Modelling.csv"

st.set_page_config(
    page_title="Bank Customer Churn Prediction", page_icon="🏦", layout="wide"
)
st.title("Bank Customer Churn Prediction")
st.caption(
    "Predicting which bank customers are most likely to leave, "
    "so retention effort can be focused where it matters most."
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    import json

    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


try:
    model = load_model()
    metrics = load_metrics()
except FileNotFoundError:
    st.error(
        "The trained model was not found. Run `python -m src.train` "
        "from the project root first."
    )
    st.stop()

best = metrics["models"]["xgboost"]
st.metric("Best model — XGBoost ROC-AUC", f"{best['roc_auc']:.3f}")
st.metric("Best model — accuracy", f"{best['accuracy']:.1%}")
st.metric(
    "Best net benefit (threshold 0.20)",
    f"${metrics['best_threshold_by_net_benefit']['net_benefit_usd']:,}",
)

tab_predict, tab_explore, tab_models, tab_retention = st.tabs(
    ["Predict a customer", "Explore the data", "Model comparison", "Retention list"]
)

with tab_predict:
    st.header("Predict a customer")
    st.write(
        "Enter a customer's details. The model returns the probability "
        "that the customer will leave the bank."
    )
    col1, col2 = st.columns(2)
    with col1:
        credit_score = st.slider("Credit score", 350, 850, 650)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.slider("Age", 18, 92, 40)
        tenure = st.slider("Tenure (years)", 0, 10, 5)
    with col2:
        balance = st.number_input("Balance ($)", 0.0, 250000.0, 50000.0)
        num_products = st.selectbox("Number of products", [1, 2, 3, 4])
        has_card = st.selectbox("Has credit card", [1, 0])
        is_active = st.selectbox("Active member", [1, 0])
        salary = st.number_input("Estimated salary ($)", 0.0, 200000.0, 100000.0)

    if st.button("Predict churn risk"):
        customer = pd.DataFrame(
            [
                {
                    "CreditScore": credit_score,
                    "Geography": geography,
                    "Gender": gender,
                    "Age": age,
                    "Tenure": tenure,
                    "Balance": balance,
                    "NumOfProducts": num_products,
                    "HasCrCard": has_card,
                    "IsActiveMember": is_active,
                    "EstimatedSalary": salary,
                    "balance_to_salary": balance / (salary + 1),
                    "has_balance": int(balance > 0),
                }
            ]
        )
        probability = float(model.predict_proba(customer)[0, 1])
        if probability >= 0.7:
            band = "High risk"
        elif probability >= 0.4:
            band = "Medium risk"
        else:
            band = "Low risk"
        st.metric("Churn probability", f"{probability:.1%}")
        st.subheader(band)
        st.progress(probability)

with tab_explore:
    st.header("Explore the data")
    df = load_data()
    st.write(f"{len(df):,} customers, {df['Exited'].mean():.1%} left the bank.")
    st.bar_chart(df.groupby("Geography")["Exited"].mean())
    st.bar_chart(df.groupby("IsActiveMember")["Exited"].mean())
    st.write(df.describe().round(2))

with tab_models:
    st.header("Model comparison")
    rows = []
    for name, m in metrics["models"].items():
        rows.append(
            {
                "Model": name.replace("_", " ").title(),
                "ROC-AUC": m["roc_auc"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1": m["f1"],
                "CV ROC-AUC": m["cv_roc_auc_mean"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.image("reports/figures/roc_curves.png")
    st.image("reports/figures/feature_importance.png")
    st.subheader("Threshold analysis")
    st.dataframe(
        pd.DataFrame(metrics["threshold_analysis"]), use_container_width=True
    )
    st.write(
        "Net benefit uses illustrative assumptions: $50 to contact a "
        "customer and $500 of value for each churner retained. "
        "A lower threshold catches more churners but wastes more offers."
    )

with tab_retention:
    st.header("Retention list")
    st.write(
        "The 100 test customers with the highest predicted churn "
        "probability, ranked first for retention outreach."
    )
    at_risk = pd.read_csv(AT_RISK_PATH)
    st.dataframe(at_risk, use_container_width=True)
