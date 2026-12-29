
"""
Technical validation of the trained customer churn model.

This script verifies that the saved pipeline can be loaded and
generate valid predictions and probabilities.

IMPORTANT:
- Uses only a small sample from the original training set.
- Does NOT load or access the test set.
- Does NOT calculate model performance metrics.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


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

TRAIN_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "X_train_raw.joblib"
)

SAMPLE_SIZE = 5


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

def load_model(model_path: Path):

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    model = joblib.load(model_path)

    print("Trained model loaded successfully.")

    return model


# ============================================================
# 3. LOAD TRAINING DATA SAMPLE
# ============================================================

def load_training_sample(
    train_data_path: Path,
    sample_size: int = SAMPLE_SIZE,
):

    if not train_data_path.exists():
        raise FileNotFoundError(
            f"Training data not found: {train_data_path}"
        )

    X_train = joblib.load(train_data_path)

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError(
            "Expected training data to be a pandas DataFrame."
        )

    if X_train.empty:
        raise ValueError("Training dataset is empty.")

    sample_size = min(sample_size, len(X_train))

    X_sample = X_train.head(sample_size).copy()

    print("Training sample loaded successfully.")

    return X_sample


# ============================================================
# 4. VALIDATE MODEL INPUT
# ============================================================

def validate_model_input(model, X_sample: pd.DataFrame):

    expected_features = model.named_steps[
        "preprocessor"
    ].n_features_in_

    received_features = X_sample.shape[1]

    if received_features != expected_features:
        raise ValueError(
            "Input feature mismatch. "
            f"Expected {expected_features}, "
            f"received {received_features}."
        )

    print("Input feature validation passed.")


# ============================================================
# 5. GENERATE PREDICTIONS
# ============================================================

def generate_predictions(model, X_sample: pd.DataFrame):

    predictions = model.predict(X_sample)

    probabilities = model.predict_proba(X_sample)

    if predictions.shape[0] != len(X_sample):
        raise ValueError(
            "Unexpected number of predictions."
        )

    if probabilities.shape != (len(X_sample), 2):
        raise ValueError(
            "Unexpected probability matrix dimensions."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Model generated non-finite probabilities."
        )

    if not np.all(
        (probabilities >= 0) & (probabilities <= 1)
    ):
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
    ):
        raise ValueError(
            "Class probabilities do not sum to 1."
        )

    if not set(np.unique(predictions)).issubset({0, 1}):
        raise ValueError(
            "Unexpected prediction classes."
        )

    print("Prediction validation passed.")
    print("Probability validation passed.")

    return predictions, probabilities


# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

def display_results(
    X_sample: pd.DataFrame,
    predictions: np.ndarray,
    probabilities: np.ndarray,
):

    results = pd.DataFrame(
        {
            "Predicted_Churn": predictions,
            "Churn_Probability": probabilities[:, 1],
            "No_Churn_Probability": probabilities[:, 0],
        },
        index=X_sample.index,
    )

    print("\nPrediction results:")
    print(results.to_string())

    print("\nPrediction summary:")
    print(
        f"Average predicted churn probability: "
        f"{probabilities[:, 1].mean():.4f}"
    )


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("CUSTOMER CHURN - FINAL MODEL TECHNICAL VALIDATION")
    print("=" * 65)

    print("\nLoading trained model...")

    model = load_model(MODEL_PATH)

    print("\nLoading training sample...")

    X_sample = load_training_sample(TRAIN_DATA_PATH)

    print(f"Sample size: {len(X_sample)}")
    print(f"Input features: {X_sample.shape[1]}")

    print("\nValidating model input...")

    validate_model_input(model, X_sample)

    print("\nGenerating predictions...")

    predictions, probabilities = generate_predictions(
        model,
        X_sample,
    )

    print("\nDisplaying results...")

    display_results(
        X_sample,
        predictions,
        probabilities,
    )

    print("\n" + "=" * 65)
    print("TECHNICAL VALIDATION COMPLETED SUCCESSFULLY")
    print("Test set used: False")
    print("=" * 65)


if __name__ == "__main__":
    main()
