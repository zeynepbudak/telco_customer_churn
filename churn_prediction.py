"""
Telco Customer Churn Prediction
===============================

Predicts which customers of a telecom company will leave (churn).

Steps
    1. Load and clean the data
    2. Exploratory data analysis (optional, --eda)
    3. Feature engineering
    4. Compare baseline models with cross-validation on the training set
    5. Tune the tree-based models on the training set
    6. Evaluate the tuned models once on the held-out test set

Usage:
    python churn_prediction.py --data data/Telco-Customer-Churn.csv
    python churn_prediction.py --data data/Telco-Customer-Churn.csv --eda
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
pd.set_option("display.width", 170)

SEED = 42
TARGET = "Churn"
SERVICES = ["PhoneService", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


# -----------------------------------------------------------------------------
# 1. Data
# -----------------------------------------------------------------------------
def load_data(path):
    """Read the data, fix column types and encode the target as 0/1."""
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # TotalCharges is empty only for new customers (tenure = 0): they have not paid anything yet.
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df.drop(columns="customerID")


def text_columns(df):
    """Names of the text (categorical) columns."""
    return df.select_dtypes(include=["object", "string"]).columns.tolist()


# -----------------------------------------------------------------------------
# 2. Exploratory data analysis
# -----------------------------------------------------------------------------
def explore(df, output):
    """Print churn rates by category and save a few plots."""
    print(f"\nRows: {len(df)}, columns: {df.shape[1]}")
    print(f"Churn rate: {df[TARGET].mean():.1%}\n")

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    print("Mean of numeric variables by churn:")
    print(df.groupby(TARGET)[num_cols].mean().round(1), "\n")

    cat_cols = text_columns(df) + ["SeniorCitizen"]
    for col in cat_cols:
        summary = df.groupby(col)[TARGET].agg(churn_rate="mean", count="size")
        print(summary.round(3), "\n")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, num_cols):
        for value, label in [(0, "Stayed"), (1, "Churned")]:
            ax.hist(df.loc[df[TARGET] == value, col], bins=30, alpha=0.6, label=label)
        ax.set_title(col)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "numeric_distributions.png", dpi=120)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 3. Feature engineering
# -----------------------------------------------------------------------------
def add_features(df):
    """Create new features from the contract, service and charge columns."""
    df = df.copy()
    df["tenure_year"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 36, 48, 60, 72],
                               labels=["0-1", "1-2", "2-3", "3-4", "4-5", "5-6"]).astype(str)
    df["engaged"] = df["Contract"].isin(["One year", "Two year"]).astype(int)
    # No online backup, no device protection and no tech support
    df["no_protection"] = ((df["OnlineBackup"] != "Yes") & (df["DeviceProtection"] != "Yes")
                           & (df["TechSupport"] != "Yes")).astype(int)
    df["young_not_engaged"] = ((df["engaged"] == 0) & (df["SeniorCitizen"] == 0)).astype(int)
    df["total_services"] = df[SERVICES].isin(["Yes", "DSL", "Fiber optic"]).sum(axis=1)
    df["any_streaming"] = ((df["StreamingTV"] == "Yes") | (df["StreamingMovies"] == "Yes")).astype(int)
    df["auto_payment"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    df["avg_monthly_charge"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["charge_increase"] = df["avg_monthly_charge"] / df["MonthlyCharges"]
    df["charge_per_service"] = df["MonthlyCharges"] / (df["total_services"] + 1)
    return df


def encode(df):
    """One-hot encode all text columns (the first level is dropped)."""
    return pd.get_dummies(df, columns=text_columns(df), drop_first=True, dtype=int)


# -----------------------------------------------------------------------------
# 4.-6. Modelling
# -----------------------------------------------------------------------------
def baseline_models():
    """Models with default settings. Distance-based models get scaled inputs."""
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "SVM": make_pipeline(StandardScaler(), SVC(random_state=SEED)),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(random_state=SEED),
        "XGBoost": XGBClassifier(random_state=SEED),
        "LightGBM": LGBMClassifier(random_state=SEED, verbose=-1),
        "CatBoost": CatBoostClassifier(random_state=SEED, verbose=False, allow_writing_files=False),
    }


def tuning_grids():
    """Models and hyperparameter grids for tuning."""
    # Each model uses one CPU core; the grid search runs the models in parallel.
    return {
        "Random Forest": (RandomForestClassifier(random_state=SEED), {
            "n_estimators": [300],
            "max_depth": [5, 8, None],
            "min_samples_split": [2, 10, 20],
            "max_features": ["sqrt", 0.5],
        }),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1), {
            "n_estimators": [100, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 5],
            "colsample_bytree": [0.5, 1.0],
        }),
        "LightGBM": (LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1), {
            "n_estimators": [100, 300, 500],
            "learning_rate": [0.01, 0.05],
            "num_leaves": [15, 31],
            "colsample_bytree": [0.5, 1.0],
        }),
        "CatBoost": (CatBoostClassifier(random_state=SEED, thread_count=1, verbose=False, allow_writing_files=False), {
            "iterations": [300, 500],
            "learning_rate": [0.03, 0.1],
            "depth": [4, 6],
        }),
    }


def test_scores(model, X_test, y_test):
    """Performance on the test set."""
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {
        "ROC AUC": roc_auc_score(y_test, prob),
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    }


def plot_importance(model, columns, path, top=20):
    """Bar chart of the most important features."""
    importance = pd.Series(model.feature_importances_, index=columns).nlargest(top).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    importance.plot.barh(ax=ax)
    ax.set_title("Feature importance")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Telco customer churn prediction")
    parser.add_argument("--data", default="data/Telco-Customer-Churn.csv", help="Path to the input CSV")
    parser.add_argument("--output", default="output", help="Folder for results and figures")
    parser.add_argument("--eda", action="store_true", help="Print the exploratory analysis")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(exist_ok=True)

    df = load_data(args.data)
    if args.eda:
        explore(df, output)

    data = encode(add_features(df))
    X, y = data.drop(columns=TARGET), data[TARGET]
    # The test set (20%) is used only once, for the final evaluation.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Training set: {len(X_train)} customers, test set: {len(X_test)} customers")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("\nBaseline models (5-fold CV ROC AUC on the training set):")
    for name, model in baseline_models().items():
        auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        print(f"  {name:<20} {auc.mean():.3f} (± {auc.std():.3f})")

    print("\nTuning (5-fold CV on the training set):")
    tuned = {}
    for name, (model, grid) in tuning_grids().items():
        search = GridSearchCV(model, grid, cv=cv, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
        tuned[name] = search.best_estimator_
        print(f"  {name:<14} CV ROC AUC {search.best_score_:.3f}  {search.best_params_}")

    # Logistic regression as a simple reference
    tuned["Logistic Regression"] = baseline_models()["Logistic Regression"].fit(X_train, y_train)

    results = pd.DataFrame({name: test_scores(m, X_test, y_test) for name, m in tuned.items()}).T
    results = results.sort_values("ROC AUC", ascending=False).round(3)
    print("\nTest set performance:")
    print(results)
    results.to_csv(output / "test_results.csv")

    best = results.drop(index="Logistic Regression").index[0]
    plot_importance(tuned[best], X.columns, output / "feature_importance.png")
    print(f"\nFeature importance of {best} saved to {output / 'feature_importance.png'}")


if __name__ == "__main__":
    main()
