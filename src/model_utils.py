from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "customer_purchase_data.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODELS_DIR / "purchase_prediction_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

NUMERIC_FEATURES = [
    "Age",
    "AnnualIncome",
    "SpendingScore",
    "PreviousPurchases",
    "TimeOnWebsite",
    "PagesViewed",
    "DiscountSensitivity",
]
CATEGORICAL_FEATURES = ["Gender"]
TARGET_COLUMN = "Purchased"


def ensure_directories() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def save_eda_plots(df: pd.DataFrame) -> None:
    ensure_directories()
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(data=df, x="Purchased", y="Age", ax=axes[0])
    axes[0].set_title("Age vs Purchase")
    sns.boxplot(data=df, x="Purchased", y="AnnualIncome", ax=axes[1])
    axes[1].set_title("Income vs Purchase")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "age_income_vs_purchase.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(data=df, x="Purchased", y="SpendingScore", ax=axes[0])
    axes[0].set_title("Spending Score vs Purchase")
    sns.boxplot(data=df, x="Purchased", y="TimeOnWebsite", ax=axes[1])
    axes[1].set_title("Time on Website vs Purchase")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "behavior_vs_purchase.png", dpi=200)
    plt.close(fig)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def train_best_model(save_artifacts: bool = True) -> dict:
    ensure_directories()
    df = load_dataset()
    save_eda_plots(df)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    }

    best_name = ""
    best_pipeline = None
    best_accuracy = -1.0
    best_predictions = None

    for name, model in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        if accuracy > best_accuracy:
            best_name = name
            best_pipeline = pipeline
            best_accuracy = accuracy
            best_predictions = predictions

    report = classification_report(y_test, best_predictions)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, best_predictions, cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix - {best_name}")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    metadata = {
        "best_model": best_name,
        "accuracy": round(best_accuracy, 4),
        "training_rows": int(len(df)),
        "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "classification_report": report,
    }

    if save_artifacts:
        joblib.dump(best_pipeline, MODEL_PATH)
        METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "pipeline": best_pipeline,
        "metadata": metadata,
    }


def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def load_or_train_model():
    if MODEL_PATH.exists():
        metadata = load_metadata()
        if metadata:
            return joblib.load(MODEL_PATH), metadata

    result = train_best_model(save_artifacts=True)
    return result["pipeline"], result["metadata"]


def predict_customer(model, customer_input: dict) -> tuple[int, str]:
    input_df = pd.DataFrame([customer_input])
    prediction = int(model.predict(input_df)[0])
    label = "YES" if prediction == 1 else "NO"
    return prediction, label
