import json
import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import Config

DATASET_PATH = Config.DATASET_PATH
MODEL_PATH = Config.MODEL_PATH
METRICS_PATH = Config.METRICS_PATH
ARTIFACTS_DIR = MODEL_PATH.parent
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the training dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    return df


def preprocess_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean and prepare the dataset for training."""
    df = df.copy()
    df = df.drop(columns=[col for col in ["Loan_ID"] if col in df.columns], errors="ignore")
    df["Gender"] = df["Gender"].fillna("Male")
    df["Married"] = df["Married"].fillna("No")
    df["Dependents"] = df["Dependents"].fillna("0")
    df["Self_Employed"] = df["Self_Employed"].fillna("No")
    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
    df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].median())
    df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].median())
    df["Education"] = df["Education"].fillna("Graduate")
    df["Property_Area"] = df["Property_Area"].fillna("Urban")
    df["ApplicantIncome"] = pd.to_numeric(df["ApplicantIncome"], errors="coerce")
    df["CoapplicantIncome"] = pd.to_numeric(df["CoapplicantIncome"], errors="coerce")
    df["ApplicantIncome"] = df["ApplicantIncome"].fillna(df["ApplicantIncome"].median())
    df["CoapplicantIncome"] = df["CoapplicantIncome"].fillna(df["CoapplicantIncome"].median())
    target = df["Loan_Status"]
    features = df.drop(columns=["Loan_Status"])
    return features, target


def train_models(features: pd.DataFrame, target: pd.Series) -> dict:
    """Train logistic regression, decision tree, and random forest models."""
    categorical_cols = features.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = features.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=500),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(random_state=42, n_estimators=150),
    }

    best = None
    best_name = ""
    results = {}
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42, stratify=target)

    for name, estimator in models.items():
        pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, pos_label="Y")
        recall = recall_score(y_test, predictions, pos_label="Y")
        f1 = f1_score(y_test, predictions, pos_label="Y")
        cm = confusion_matrix(y_test, predictions)
        cv_score = cross_val_score(pipeline, features, target, cv=5).mean()
        results[name] = {
            "accuracy": round(float(accuracy), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "confusion_matrix": cm.tolist(),
            "cross_val_score": round(float(cv_score), 4),
            "pipeline": pipeline,
        }
        if best is None or results[name]["accuracy"] > best:
            best = results[name]["accuracy"]
            best_name = name

    best_pipeline = results[best_name]["pipeline"]
    artifact = {
        "model": best_pipeline,
        "metrics": {
            "model_name": best_name,
            "accuracy": results[best_name]["accuracy"],
            "precision": results[best_name]["precision"],
            "recall": results[best_name]["recall"],
            "f1": results[best_name]["f1"],
            "confusion_matrix": results[best_name]["confusion_matrix"],
            "cross_val_score": results[best_name]["cross_val_score"],
        },
    }
    joblib.dump(artifact, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as handle:
        json.dump(artifact["metrics"], handle, indent=2)
    return results


def save_plots():
    """Generate summary plots for the dashboard."""
    df = load_dataset(DATASET_PATH)
    df = df.copy()
    df["Loan_Status"].fillna("Y", inplace=True)
    os.makedirs(ARTIFACTS_DIR / "plots", exist_ok=True)
    plt.figure(figsize=(6, 4))
    df["Loan_Status"].value_counts().plot(kind="pie", autopct="%1.1f%%", startangle=90)
    plt.title("Loan Status Distribution")
    plt.ylabel("")
    plt.savefig(ARTIFACTS_DIR / "plots" / "loan_status_pie.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x="Property_Area", hue="Loan_Status")
    plt.title("Loan Status by Property Area")
    plt.savefig(ARTIFACTS_DIR / "plots" / "loan_status_bar.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.lineplot(data=df, x="Loan_Amount_Term", y="ApplicantIncome", errorbar=None)
    plt.title("Income Trend")
    plt.savefig(ARTIFACTS_DIR / "plots" / "income_trend.png")
    plt.close()


def main():
    """Entry point for training the model."""
    df = load_dataset(DATASET_PATH)
    features, target = preprocess_dataset(df)
    results = train_models(features, target)
    save_plots()
    print("Training complete. Best model:", results)


if __name__ == "__main__":
    main()
