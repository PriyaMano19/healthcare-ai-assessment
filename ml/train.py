from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "diabetes.csv"
MODEL_DIR = BASE_DIR / "ml" / "models"

COLUMNS = [
    "pregnancies",
    "glucose",
    "blood_pressure",
    "skin_thickness",
    "insulin",
    "bmi",
    "diabetes_pedigree_function",
    "age",
    "outcome"
]

FEATURES = COLUMNS[:-1]
TARGET = "outcome"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

def load_dataset():
    df = pd.read_csv(DATA_PATH, names=COLUMNS)

    zero_as_missing = [
        "glucose",
        "blood_pressure",
        "skin_thickness",
        "insulin",
        "bmi"
    ]

    df[zero_as_missing] = df[zero_as_missing].replace(0, float("nan"))

    return df

def build_pipeline(model):
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                FEATURES
            )
        ]
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", model)
    ])


def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0)
    }

    print(f"\n{name}")
    print(metrics)
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions, zero_division=0))

    return metrics


def main():
    df = load_dataset()

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        )
    }

    results = {}

    for name, estimator in models.items():
        pipeline = build_pipeline(estimator)
        pipeline.fit(X_train, y_train)

        results[name] = {
            "pipeline": pipeline,
            "metrics": evaluate_model(name, pipeline, X_test, y_test)
        }

    best_model_name = max(
        results,
        key=lambda name: results[name]["metrics"]["f1_score"]
    )

    best_pipeline = results[best_model_name]["pipeline"]

    joblib.dump(
        best_pipeline,
        MODEL_DIR / "diabetes_classifier.joblib"
    )

    print(f"\nSelected model: {best_model_name}")
    print("Saved model successfully.")


if __name__ == "__main__":
    main()