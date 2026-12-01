"""Data loading and preprocessing.

The preprocessing is built as a scikit-learn Pipeline, so the same
transformations are applied to training and test data, and to new
customers at prediction time. Fitting the preprocessing only on the
training data avoids leaking information from the test set.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CATEGORICAL_FEATURES, ID_COLUMNS, NUMERIC_FEATURES, TARGET


def load_data(path):
    """Load the raw customer file and drop identifier columns."""
    df = pd.read_csv(path)
    df = df.drop(columns=ID_COLUMNS, errors="ignore")
    return df


def add_features(df):
    """Add two features that follow directly from the raw columns.

    balance_to_salary: a customer's balance relative to their income.
    A large balance held by a low-income customer behaves differently
    from the same balance held by a high-income customer.

    has_balance: whether the customer holds any balance at all. A
    zero balance is common in this data and is a different state
    from a small positive balance.
    """
    df = df.copy()
    df["balance_to_salary"] = df["Balance"] / (df["EstimatedSalary"] + 1)
    df["has_balance"] = (df["Balance"] > 0).astype(int)
    return df


def split_features_target(df):
    """Split a dataframe into the feature matrix and the target."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def build_preprocessor():
    """Return the preprocessing step used by every model.

    Numerical features are scaled (required by logistic regression,
    harmless for tree models). Categorical features are one-hot
    encoded. Missing values, if any appear in new data, are filled
    with the training median / most frequent value.
    """
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES + ["balance_to_salary", "has_balance"]),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )
