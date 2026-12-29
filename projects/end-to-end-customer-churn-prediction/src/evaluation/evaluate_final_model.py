
"""
Final evaluation of the customer churn prediction model.

The selected model is evaluated once using the independent test set.

IMPORTANT:
- The model is already trained using the complete training set.
- The test set is used only for final evaluation.
- Test results must not be used for model selection or tuning.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "final_model"
    / "final_model.joblib"
)

DATA_DIR = PROJECT_ROOT / "data" / "processed"

X_TEST_PATH = DATA_DIR / "X_test_raw.joblib"
Y_TEST_PATH = DATA_DIR / "y_test.csv"

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "final_evaluation"

TARGET_COLUMN = "Churn"
POSITIVE_CLASS = 1


# ============================================================
# 2. LOAD FINAL MODEL
# ============================================================

def load_model(model_path: Path):

    if not model_path.exists():
        raise FileNotFoundError(
            f"Final model not found: {model_path}"
        )

    model = joblib.load(model_path)

    print("Final model loaded successfully.")

    return model


# ============================================================
# 3. LOAD TEST DATA
# ============================================================

def load_test_data(
    X_test_path: Path,
    y_test_path: Path,
):

    if not X_test_path.exists():
        raise FileNotFoundError(
            f"Test features not found: {X_test_path}"
        )

    if not y_test_path.exists():
        raise FileNotFoundError(
            f"Test target not found: {y_test_path}"
        )

    X_test = joblib.load(X_test_path)

    y_test_df = pd.read_csv(y_test_path)

    if TARGET_COLUMN not in y_test_df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    y_test = y_test_df[TARGET_COLUMN]

    if len(X_test) != len(y_test):
        raise ValueError(
            "Test features and target have different lengths."
        )

    if X_test.empty:
        raise ValueError("Test dataset is empty.")

    if y_test.isna().any():
        raise ValueError("Test target contains missing values.")

    print("Test dataset loaded successfully.")
    print(f"Test samples: {len(X_test)}")
    print(f"Input features: {X_test.shape[1]}")

    return X_test, y_test


# ============================================================
# 4. GENERATE TEST PREDICTIONS
# ============================================================

def generate_predictions(model, X_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)

    classes = list(model.classes_)

    if POSITIVE_CLASS not in classes:
        raise ValueError(
            "Positive class 1 not found in model classes."
        )

    positive_class_index = classes.index(POSITIVE_CLASS)

    churn_probabilities = probabilities[:, positive_class_index]

    if not np.isfinite(churn_probabilities).all():
        raise ValueError(
            "Model generated non-finite probabilities."
        )

    if not np.all(
        (churn_probabilities >= 0)
        & (churn_probabilities <= 1)
    ):
        raise ValueError(
            "Invalid probability values."
        )

    return predictions, churn_probabilities


# ============================================================
# 5. CALCULATE FINAL METRICS
# ============================================================

def calculate_metrics(
    y_test,
    predictions,
    churn_probabilities,
):

    metrics = {
        "accuracy": accuracy_score(
            y_test,
            predictions,
        ),
        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_test,
            churn_probabilities,
        ),
        "pr_auc": average_precision_score(
            y_test,
            churn_probabilities,
        ),
    }

    return metrics


# ============================================================
# 6. DISPLAY METRICS
# ============================================================

def display_metrics(metrics: dict):

    print("\nFINAL TEST METRICS")
    print("-" * 45)

    for metric_name, value in metrics.items():

        print(
            f"{metric_name.replace('_', ' ').title():<20}: "
            f"{value:.4f}"
        )


# ============================================================
# 7. GENERATE CONFUSION MATRIX
# ============================================================

def generate_confusion_matrix(
    y_test,
    predictions,
    output_dir: Path,
):

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    print("\nCONFUSION MATRIX")
    print("-" * 45)
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "No Churn (0)",
            "Churn (1)",
        ],
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    ax.set_title("Customer Churn - Final Confusion Matrix")

    fig.tight_layout()

    output_path = output_dir / "confusion_matrix.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Confusion matrix saved to: {output_path}")

    return cm


# ============================================================
# 8. GENERATE CLASSIFICATION REPORT
# ============================================================

def generate_classification_report(
    y_test,
    predictions,
):

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=[
            "No Churn",
            "Churn",
        ],
        output_dict=True,
        zero_division=0,
    )

    print("\nCLASSIFICATION REPORT")
    print("-" * 45)

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[
                "No Churn",
                "Churn",
            ],
            zero_division=0,
        )
    )

    return report


# ============================================================
# 9. SAVE EVALUATION RESULTS
# ============================================================

def save_evaluation_results(
    metrics: dict,
    confusion_matrix_values: np.ndarray,
    classification_report_values: dict,
    output_dir: Path,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {
        "evaluation_date_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "model": "Logistic_Regression",
        "evaluation_dataset": "Independent Test Set",
        "test_samples": 1409,
        "test_set_used_for_model_selection": False,
        "metrics": {
            name: float(value)
            for name, value in metrics.items()
        },
        "confusion_matrix": (
            confusion_matrix_values.tolist()
        ),
        "classification_report": classification_report_values,
    }

    results_path = output_dir / "evaluation_results.json"

    with open(
        results_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        f"\nEvaluation results saved to: {results_path}"
    )


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("CUSTOMER CHURN - FINAL MODEL EVALUATION")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading final model...")

    model = load_model(MODEL_PATH)

    print("\nLoading independent test set...")

    X_test, y_test = load_test_data(
        X_TEST_PATH,
        Y_TEST_PATH,
    )

    print("\nGenerating predictions...")

    predictions, churn_probabilities = generate_predictions(
        model,
        X_test,
    )

    print("\nCalculating final metrics...")

    metrics = calculate_metrics(
        y_test,
        predictions,
        churn_probabilities,
    )

    display_metrics(metrics)

    cm = generate_confusion_matrix(
        y_test,
        predictions,
        OUTPUT_DIR,
    )

    report = generate_classification_report(
        y_test,
        predictions,
    )

    save_evaluation_results(
        metrics,
        cm,
        report,
        OUTPUT_DIR,
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL EVALUATION COMPLETED")
    print("Test set used: True")
    print("Model selection performed using test set: False")
    print("=" * 65)


if __name__ == "__main__":
    main()
