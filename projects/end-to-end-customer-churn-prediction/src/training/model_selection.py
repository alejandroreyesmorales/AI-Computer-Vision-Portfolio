
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

from src.data.preprocessing import (
    NUMERIC_FEATURES,
    build_preprocessor,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "model_selection"

# MLflow SQLite backend.
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH}"

EXPERIMENT_NAME = "Customer_Churn_Model_Selection"

RANDOM_STATE = 42
N_SPLITS = 5

TARGET_COLUMN = "Churn"


# ============================================================
# Model configurations
# ============================================================

MODEL_CONFIGS = {
    "Logistic_Regression": {
        "model": LogisticRegression(
            alpha=1.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "parameters": {
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": RANDOM_STATE,
        },
    },

    "XGBoost": {
        "model": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "parameters": {
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        },
    },
}


# ============================================================
# Load training data
# ============================================================

def load_training_data() -> tuple[pd.DataFrame, pd.Series]:
    """
    Load the original training features and target.

    Only the original training partition is loaded.
    The test partition remains untouched.
    """

    X_train_path = DATA_DIR / "X_train_raw.joblib"
    y_train_path = DATA_DIR / "y_train.csv"

    if not X_train_path.exists():
        raise FileNotFoundError(
            f"Training features not found: {X_train_path}"
        )

    if not y_train_path.exists():
        raise FileNotFoundError(
            f"Training target not found: {y_train_path}"
        )

    X_train = joblib.load(X_train_path)

    y_train = pd.read_csv(y_train_path)[TARGET_COLUMN]

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError(
            "X_train must be a pandas DataFrame."
        )

    if X_train.empty:
        raise ValueError(
            "The training feature dataset is empty."
        )

    if y_train.empty:
        raise ValueError(
            "The training target dataset is empty."
        )

    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train have different numbers of samples."
        )

    if y_train.isna().any():
        raise ValueError(
            "Missing values detected in the training target."
        )

    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError(
            "Unexpected target values. Expected binary values 0 and 1."
        )

    if X_train.isna().all(axis=0).any():
        raise ValueError(
            "At least one training feature contains only missing values."
        )

    print("\nTraining dataset loaded successfully.")
    print(f"Samples: {len(X_train)}")
    print(f"Features: {X_train.shape[1]}")

    return X_train, y_train


# ============================================================
# Build preprocessing and model pipeline
# ============================================================

def build_model_pipeline(
    model,
    feature_columns: list[str],
) -> Pipeline:
    """
    Build a complete preprocessing and classification pipeline.

    Preprocessing is fitted independently inside each CV fold.
    """

    categorical_features = [
        column
        for column in feature_columns
        if column not in NUMERIC_FEATURES
    ]

    preprocessor = build_preprocessor(
        numeric_features=NUMERIC_FEATURES,
        categorical_features=categorical_features,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clone(model)),
        ]
    )

    return pipeline


# ============================================================
# Configure MLflow
# ============================================================

def configure_mlflow() -> None:
    """Configure local MLflow tracking using SQLite."""

    MLFLOW_DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    print(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
    print(f"MLflow experiment: {EXPERIMENT_NAME}")


# ============================================================
# Cross-validation
# ============================================================

def evaluate_model(
    model_name: str,
    model,
    parameters: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict:
    """
    Evaluate a model using stratified 5-fold cross-validation.

    Training and validation accuracy are calculated for each fold.

    Model selection is based exclusively on mean validation accuracy.
    """

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    training_accuracies = []
    validation_accuracies = []

    feature_columns = X_train.columns.tolist()

    print("\n" + "=" * 65)
    print(f"MODEL: {model_name}")
    print("=" * 65)

    with mlflow.start_run(run_name=model_name):

        # Log experiment configuration.
        mlflow.log_params(parameters)

        mlflow.log_param("model_name", model_name)
        mlflow.log_param("n_splits", N_SPLITS)
        mlflow.log_param("shuffle", True)
        mlflow.log_param("cv_random_state", RANDOM_STATE)

        mlflow.log_param(
            "selection_metric",
            "mean_validation_accuracy",
        )

        mlflow.log_param(
            "training_samples",
            len(X_train),
        )

        # Log the effective alpha for Logistic Regression.
        if model_name == "Logistic_Regression":
            effective_alpha = 1.0 / parameters["C"]

            mlflow.log_param(
                "effective_alpha",
                effective_alpha,
            )

        # Execute cross-validation.
        for fold, (train_indices, val_indices) in enumerate(
            cv.split(X_train, y_train),
            start=1,
        ):

            print(f"\nFold {fold}/{N_SPLITS}")

            X_fold_train = X_train.iloc[train_indices]
            X_fold_val = X_train.iloc[val_indices]

            y_fold_train = y_train.iloc[train_indices]
            y_fold_val = y_train.iloc[val_indices]

            # Build a new pipeline for this fold.
            pipeline = build_model_pipeline(
                model=model,
                feature_columns=feature_columns,
            )

            # Fit only using the training portion of the fold.
            pipeline.fit(
                X_fold_train,
                y_fold_train,
            )

            # Predictions on training and validation subsets.
            y_train_pred = pipeline.predict(X_fold_train)
            y_val_pred = pipeline.predict(X_fold_val)

            # Calculate accuracy.
            train_accuracy = accuracy_score(
                y_fold_train,
                y_train_pred,
            )

            validation_accuracy = accuracy_score(
                y_fold_val,
                y_val_pred,
            )

            training_accuracies.append(
                float(train_accuracy)
            )

            validation_accuracies.append(
                float(validation_accuracy)
            )

            print(
                f"Train Accuracy:      {train_accuracy:.4f}"
            )

            print(
                f"Validation Accuracy: {validation_accuracy:.4f}"
            )

            # Log fold metrics.
            mlflow.log_metric(
                f"train_accuracy_fold_{fold}",
                train_accuracy,
            )

            mlflow.log_metric(
                f"validation_accuracy_fold_{fold}",
                validation_accuracy,
            )

        # Calculate mean and standard deviation.
        mean_train_accuracy = float(
            np.mean(training_accuracies)
        )

        std_train_accuracy = float(
            np.std(training_accuracies, ddof=1)
        )

        mean_validation_accuracy = float(
            np.mean(validation_accuracies)
        )

        std_validation_accuracy = float(
            np.std(validation_accuracies, ddof=1)
        )

        # Log aggregate metrics.
        mlflow.log_metrics(
            {
                "mean_train_accuracy": mean_train_accuracy,
                "std_train_accuracy": std_train_accuracy,
                "mean_validation_accuracy": mean_validation_accuracy,
                "std_validation_accuracy": std_validation_accuracy,
            }
        )

        print("\nCross-validation summary:")

        print(
            f"Mean Train Accuracy:      "
            f"{mean_train_accuracy:.4f} "
            f"+/- {std_train_accuracy:.4f}"
        )

        print(
            f"Mean Validation Accuracy: "
            f"{mean_validation_accuracy:.4f} "
            f"+/- {std_validation_accuracy:.4f}"
        )

        results = {
            "model": model_name,
            "training_accuracies": training_accuracies,
            "validation_accuracies": validation_accuracies,
            "mean_train_accuracy": mean_train_accuracy,
            "std_train_accuracy": std_train_accuracy,
            "mean_validation_accuracy": mean_validation_accuracy,
            "std_validation_accuracy": std_validation_accuracy,
            "parameters": parameters,
        }

    return results


# ============================================================
# Save experiment results
# ============================================================

def save_results(results: list[dict]) -> None:
    """Save cross-validation results in CSV and JSON formats."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_rows = []

    for result in results:

        summary_rows.append(
            {
                "model": result["model"],
                "mean_train_accuracy": result["mean_train_accuracy"],
                "std_train_accuracy": result["std_train_accuracy"],
                "mean_validation_accuracy": result[
                    "mean_validation_accuracy"
                ],
                "std_validation_accuracy": result[
                    "std_validation_accuracy"
                ],
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        OUTPUT_DIR / "model_selection_results.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "model_selection_results.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    print("\nExperiment results saved.")


# ============================================================
# Select best model
# ============================================================

def select_best_model(results: list[dict]) -> dict:
    """
    Select the best model exclusively using mean validation accuracy.
    """

    if not results:
        raise ValueError(
            "No model evaluation results were provided."
        )

    best_model = max(
        results,
        key=lambda result: result["mean_validation_accuracy"],
    )

    selection = {
        "selected_model": best_model["model"],
        "selection_metric": "mean_validation_accuracy",
        "mean_validation_accuracy": best_model[
            "mean_validation_accuracy"
        ],
        "std_validation_accuracy": best_model[
            "std_validation_accuracy"
        ],
        "parameters": best_model["parameters"],
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_DIR / "best_model_selection.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            selection,
            file,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("MODEL SELECTION RESULT")
    print("=" * 65)

    print(
        f"Selected model: {selection['selected_model']}"
    )

    print(
        "Mean Validation Accuracy: "
        f"{selection['mean_validation_accuracy']:.4f}"
    )

    print(
        "Validation Accuracy Std: "
        f"{selection['std_validation_accuracy']:.4f}"
    )

    print(
        "\nSelection based exclusively on Mean Validation Accuracy."
    )

    return selection


# ============================================================
# Main execution
# ============================================================

def main() -> None:
    """Run the complete model selection experiment."""

    print("\nCUSTOMER CHURN - MODEL SELECTION")
    print("=" * 65)

    # Configure MLflow.
    configure_mlflow()

    # Load only the original training partition.
    X_train, y_train = load_training_data()

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Features: {X_train.shape[1]}")

    print(
        f"Target distribution:\n"
        f"{y_train.value_counts(normalize=True)}"
    )

    all_results = []

    # Evaluate each candidate model.
    for model_name, config in MODEL_CONFIGS.items():

        result = evaluate_model(
            model_name=model_name,
            model=config["model"],
            parameters=config["parameters"],
            X_train=X_train,
            y_train=y_train,
        )

        all_results.append(result)

    # Save experiment results.
    save_results(all_results)

    # Select the best model.
    select_best_model(all_results)

    print(
        "\nModel selection experiment completed successfully."
    )

    print(f"\nResults directory: {OUTPUT_DIR}")
    print(f"MLflow database: {MLFLOW_DB_PATH}")


if __name__ == "__main__":
    main()
