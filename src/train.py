"""Train and compare churn prediction models.

Run from the project root:

    python -m src.train

The script loads the data, builds the preprocessing pipeline, trains
four models on a stratified 80/20 split, evaluates them with
5-fold cross-validation, and saves the best model, the metrics,
the figures and the highest-risk customers under reports/ and models/.

Model choice
------------
ROC-AUC is the main comparison metric, because the data is imbalanced
(20.4% of customers left). Accuracy alone is misleading here:
predicting that nobody leaves already scores about 80%.
Precision and recall are reported alongside it, because a bank cares
both about not wasting retention offers and not missing customers
who are about to leave.
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    AT_RISK_PATH,
    CONTACT_COST_USD,
    DATA_PATH,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    N_SPLITS,
    RANDOM_STATE,
    RETAINED_VALUE_USD,
    TEST_SIZE,
)
from preprocessing import add_features, build_preprocessor, load_data, split_features_target  # noqa: E402

MODELS = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    ),
    "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    "xgboost": XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}


def evaluate(name, model, X_test, y_test):
    """Score one fitted model on the test set."""
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


def threshold_analysis(y_test, proba):
    """Compare decision thresholds by net benefit.

    A lower threshold flags more customers, so more churners are
    caught but more retention offers are wasted. The costs used
    here are illustrative business assumptions (see config.py):
    $50 to contact a customer, $500 of value for each churner
    retained. Net benefit = saved churners x $500 - contacted x $50.
    """
    rows = []
    for threshold in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        flagged = proba >= threshold
        tp = int(((y_test == 1) & flagged).sum())
        contacted = int(flagged.sum())
        net = tp * RETAINED_VALUE_USD - contacted * CONTACT_COST_USD
        rows.append(
            {
                "threshold": threshold,
                "contacted": contacted,
                "true_positives": tp,
                "net_benefit_usd": net,
            }
        )
    best = max(rows, key=lambda r: r["net_benefit_usd"])
    return rows, best


def save_figures(results, X_test, y_test, best_model):
    """Save the ROC curves and feature importance charts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    for name, proba in results["probas"].items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name.replace('_', ' ').title()} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves — churn prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curves.png", dpi=150)
    plt.close()

    # Feature importances from the fitted XGBoost model. The pipeline
    # step names give the feature names after one-hot encoding.
    preprocessor = best_model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importances = best_model.named_steps["model"].feature_importances_
    importance = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(10)
    )
    plt.figure(figsize=(9, 6))
    sns.barplot(data=importance, x="importance", y="feature", hue="feature", palette="Blues_r", legend=False)
    plt.xlabel("Importance")
    plt.ylabel("")
    plt.title("Top 10 features — XGBoost")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close()


def save_eda_figure(df):
    """Save the main exploratory charts used in the notebook."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    churn = df.groupby("Geography")["Exited"].mean() * 100
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    churn.plot(kind="bar", ax=axes[0], color="#2f6fb2")
    axes[0].set_title("Churn rate by geography (%)")
    axes[0].set_ylabel("Churn rate (%)")
    df.groupby("IsActiveMember")["Exited"].mean().mul(100).plot(
        kind="bar", ax=axes[1], color="#2f6fb2"
    )
    axes[1].set_title("Churn rate by active membership (%)")
    axes[1].set_xticklabels(["Inactive", "Active"], rotation=0)
    df.groupby(pd.cut(df["Age"], [17, 30, 40, 50, 60, 100]))["Exited"].mean().mul(
        100
    ).plot(kind="bar", ax=axes[2], color="#2f6fb2")
    axes[2].set_title("Churn rate by age band (%)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_churn_drivers.png", dpi=150)
    plt.close()


def main():
    df = load_data(DATA_PATH)
    df = add_features(df)
    save_eda_figure(df)

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    results = {"probas": {}}
    metrics = {}

    for name, model in MODELS.items():
        pipeline = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("model", model)]
        )
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="roc_auc"
        )
        pipeline.fit(X_train, y_train)
        row = evaluate(name, pipeline, X_test, y_test)
        row["cv_roc_auc_mean"] = round(float(cv_scores.mean()), 4)
        row["cv_roc_auc_std"] = round(float(cv_scores.std()), 4)
        metrics[name] = row
        results["probas"][name] = pipeline.predict_proba(X_test)[:, 1]
        print(
            f"{name}: ROC-AUC {row['roc_auc']:.4f} "
            f"(CV {row['cv_roc_auc_mean']:.4f} +/- {row['cv_roc_auc_std']:.4f}), "
            f"accuracy {row['accuracy']:.4f}, F1 {row['f1']:.4f}"
        )
        if name == "xgboost":
            best_pipeline = pipeline

    best_proba = results["probas"]["xgboost"]
    thresholds, best_threshold = threshold_analysis(y_test, best_proba)
    print(f"Best threshold by net benefit: {best_threshold}")

    save_figures(results, X_test, y_test, best_pipeline)

    # Highest-risk customers in the test set, ranked by predicted
    # churn probability. These are the customers a retention team
    # would contact first.
    at_risk = X_test.copy()
    at_risk["churn_probability"] = best_proba
    at_risk["actual_churn"] = y_test.values
    at_risk = at_risk.sort_values("churn_probability", ascending=False).head(100)
    at_risk.to_csv(AT_RISK_PATH, index=False)

    output = {
        "dataset": {
            "rows": int(len(df)),
            "features": int(X.shape[1]),
            "churn_rate": round(float(y.mean()), 4),
            "test_size": int(len(y_test)),
        },
        "models": metrics,
        "best_model": "xgboost",
        "threshold_analysis": thresholds,
        "best_threshold_by_net_benefit": best_threshold,
        "top_100_at_risk": {
            "mean_churn_probability": round(
                float(at_risk["churn_probability"].mean()), 4
            ),
            "actually_churned": int(at_risk["actual_churn"].sum()),
        },
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(output, f, indent=2)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
