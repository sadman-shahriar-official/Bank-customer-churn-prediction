# Bank Customer Churn Prediction

Predict which bank customers are most likely to leave, so retention
effort can be focused on the customers at highest risk.

Customer churn is expensive: acquiring a new customer costs far more
than keeping an existing one. This project builds a classification
model on 10,000 bank customers, compares four models, and turns the
best model's probabilities into a retention decision — who to contact,
at what threshold, and what that decision is worth.

## Results

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 | CV ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.774 | 0.809 | 0.598 | 0.187 | 0.285 | 0.763 ± 0.021 |
| Random Forest | 0.853 | 0.858 | 0.760 | 0.442 | 0.559 | 0.851 ± 0.012 |
| HistGradientBoosting | 0.859 | 0.858 | 0.738 | 0.469 | 0.574 | 0.857 ± 0.013 |
| **XGBoost** | **0.865** | **0.871** | **0.795** | **0.494** | **0.609** | **0.864 ± 0.011** |

XGBoost is the best model on every metric. Its test-set confusion
matrix (threshold 0.50) is [[1541, 52], [206, 201]].

Accuracy alone is misleading here: 79.6% of customers stayed, so
predicting that nobody leaves already scores about 80%. ROC-AUC,
precision and recall are the metrics that matter, and all models
are compared with 5-fold stratified cross-validation as well as
on a held-out test set.

## What the data shows

- **Geography:** customers in Germany left at 32.4%, compared with
  16.2% in France and 16.7% in Spain.
- **Activity:** inactive members left at 26.9%, active members at 14.3%.
- **Gender:** female customers left at 25.1%, male customers at 16.5%.
- **Age:** churn rises sharply with age — 7.5% at 18–30, 12.1% at
  31–40, 34.0% at 41–50, 56.2% at 51–60, then 24.8% above 60.
  Churned customers were on average 44.8 years old, compared with
  37.4 for customers who stayed.
- **Products:** customers with 1 product left at 27.7% and with
  2 products at 7.6%. The 3-product (82.7%) and 4-product (100%)
  rates look extreme, but those groups are small (266 and 60
  customers), so they should not be over-claimed.
- **Balance:** churned customers held a higher average balance
  ($91,109 vs $72,745). Credit score differed little
  (645 vs 652 on average).

The most important features for the XGBoost model were number of
products, active membership, age, being in Germany, and whether
the customer holds any balance at all.

![Churn drivers](reports/figures/eda_churn_drivers.png)
![ROC curves](reports/figures/roc_curves.png)
![Feature importance](reports/figures/feature_importance.png)

## From probability to a decision

A model output is not a decision. The default 0.50 threshold is
rarely the best business choice, so thresholds were compared by
net benefit, using illustrative assumptions: $50 to contact a
customer and $500 of value for each churner retained.

| Threshold | Customers contacted | Churners caught | Net benefit |
| --- | --- | --- | --- |
| 0.20 | 640 | 311 | **$123,500** |
| 0.30 | 441 | 264 | $109,950 |
| 0.40 | 335 | 231 | $98,750 |
| 0.50 | 253 | 201 | $87,850 |
| 0.60 | 190 | 162 | $71,500 |
| 0.70 | 151 | 137 | $60,950 |

The best business threshold is 0.20, not 0.50. At 0.20 the model
flags 640 of the 2,000 test customers and catches 311 of the 407
churners in the test set.

The 100 test customers with the highest predicted churn probability
are listed in `reports/at_risk_customers.csv`. Their mean predicted
probability is 0.926, and 94 of the 100 actually left — this is the
list a retention team would contact first.

## Project structure

```
bank-customer-churn-prediction/
├── app.py                  # Streamlit web app (uses the trained model)
├── requirements.txt        # Pinned dependencies
├── data/
│   ├── README.md           # Dataset description and column definitions
│   └── raw/
│       └── Churn_Modelling.csv
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_model_training_and_evaluation.ipynb
├── src/
│   ├── config.py           # Paths, constants and cost assumptions
│   ├── preprocessing.py    # Loading, feature engineering, pipeline
│   ├── train.py            # Train, evaluate and save all models
│   └── predict.py          # Predict churn for a single customer
├── models/
│   └── xgboost_model.joblib
└── reports/
    ├── metrics.json
    ├── at_risk_customers.csv
    └── figures/
        ├── eda_churn_drivers.png
        ├── roc_curves.png
        └── feature_importance.png
```

## How to run

```bash
pip install -r requirements.txt
python -m src.train
```

This retrains all four models, regenerates the figures and metrics,
and saves the trained XGBoost model to `models/`.

Predict churn for a single customer:

```bash
python -m src.predict
```

Run the web app:

```bash
streamlit run app.py
```

The app has four tabs: predict a customer, explore the data, compare
the models, and review the retention list.

## Method

1. **Exploratory analysis** — churn rates by geography, gender,
   activity, age and number of products; distributions of age,
   balance, credit score and salary; missing values (none found).
2. **Preprocessing** — identifier columns (`RowNumber`,
   `CustomerId`, `Surname`) are dropped. Two features are added:
   balance relative to salary, and whether the customer holds any
   balance. Categorical features are one-hot encoded and numerical
   features are scaled, all inside a scikit-learn Pipeline so the
   same steps apply at training and prediction time.
3. **Modelling** — Logistic Regression (interpretable baseline),
   Random Forest, HistGradientBoosting and XGBoost, trained on a
   stratified 80/20 split (seed 42) and compared with 5-fold
   stratified cross-validation.
4. **Evaluation** — ROC-AUC as the main metric, with accuracy,
   precision, recall, F1 and confusion matrices. Thresholds are
   compared by net benefit, not by F1 alone.
5. **Deployment** — the trained model is saved and served through
   a Streamlit app that takes a customer's details and returns a
   churn probability and risk band.

## Dataset

`Churn_Modelling.csv` — 10,000 bank customers, 14 columns,
2,037 (20.37%) left the bank. There are no missing values.
The file is listed in `.gitignore`; place it in `data/raw/`
(see `data/README.md` for the column definitions).

## Limitations

- This is a public dataset with no transaction history, so the
  model can only use the customer snapshot it contains. Real
  churn behaviour also depends on service use over time.
- The $50 / $500 cost figures are illustrative assumptions used
  to compare thresholds, not values measured from the data.
- The 3- and 4-product churn rates rest on small groups and
  should not be quoted without that caveat.
- The model predicts churn risk; it does not explain why an
  individual customer leaves, and it should not be used as the
  sole basis for a decision about a customer.

## Future work

- Add transaction and contact history if available, so behaviour
  over time can be used as features.
- Tune the XGBoost hyperparameters with a proper search instead
  of fixed values.
- Add probability calibration and check that predicted
  probabilities match observed churn rates.
- Monitor the model over time: churn patterns change, so a model
  trained once will drift.
