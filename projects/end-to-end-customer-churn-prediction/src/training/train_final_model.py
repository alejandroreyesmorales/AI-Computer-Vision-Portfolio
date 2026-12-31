
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.preprocessing import (
    NUMERIC_FEATURES,
    build_preprocessor,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

MODEL_SELECTION_DIR = (
    PROJECT_ROOT / "artifacts" / "model_selection"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "artifacts" / "final_model"
)

MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH}"

EXPERIMENT_NAME = "Customer_Churn_Final_Training"

TARGET_COLUMN = "Churn"


# ============================================================
# Load selected model configuration
# ============================================================

def load_model_selection() -> dict:
    """Load the model selected during Model Selection."""

    selection_path = (
        MODEL_SELECTION_DIR / "best_model_selection.json"
    )

    if not selection_path.exists():
        raise FileNotFoundError(
            f"Model selection file not found: {selection_path}"
        )

    with open(
        selection_path,
        "r",
        encoding="utf-8",
    ) as file:
        selection = json.load(file)

    if selection["selected_model"] != "Logistic_Regression":
        raise ValueError(
            "This training script currently supports "
            "Logistic Regression only."
        )

    print("\nSelected model configuration loaded:")
    print(json.dumps(selection, indent=4))

    return selection


# ============================================================
# Load complete training dataset
# ============================================================

def load_training_data() -> tuple[pd.DataFrame, pd.Series]:
    """
    Load the complete original training partition.

    The independent test partition is not loaded or accessed.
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

    y_train_df = pd.read_csv(y_train_path)

    if TARGET_COLUMN not in y_train_df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found "
            "in training target file."
        )

    y_train = y_train_df[TARGET_COLUMN]

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError(
            "X_train must be a pandas DataFrame."
        )

    if X_train.empty:
        raise ValueError(
            "Training feature dataset is empty."
        )

    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train have different sample counts."
        )

    if y_train.isna().any():
        raise ValueError(
            "Missing values detected in training target."
        )

    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError(
            "Unexpected target values. Expected 0 and 1."
        )

    print("\nTraining dataset:")
    print(f"Samples: {len(X_train)}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Target distribution:\n{y_train.value_counts()}")

    return X_train, y_train


# ============================================================
# Build final model pipeline
# ============================================================

def build_final_pipeline(
    parameters: dict,
    feature_columns: list[str],
) -> Pipeline:
    """
    Build the final preprocessing and classification pipeline.

    The preprocessor is fitted on the complete training partition.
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

    # Convert the selected C parameter to alpha.
    # alpha = 1 / C preserves the original regularization.
    regularization_c = parameters.get("C", 1.0)

    if regularization_c <= 0:
        raise ValueError(
            "The Logistic Regression C parameter must be positive."
        )

    regularization_alpha = 1.0 / regularization_c

    model = LogisticRegression(
        alpha=regularization_alpha,
        solver=parameters.get("solver", "lbfgs"),
        max_iter=parameters.get("max_iter", 1000),
        random_state=parameters.get("random_state", 42),
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    return pipeline


# ============================================================
# Configure MLflow
# ============================================================

def configure_mlflow() -> None:
    """Configure MLflow using the existing SQLite database."""

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    print(f"\nMLflow tracking URI: {MLFLOW_TRACKING_URI}")
    print(f"MLflow experiment: {EXPERIMENT_NAME}")


# ============================================================
# Train final model
# ============================================================

def train_final_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Fit the complete pipeline using all original training samples."""

    print("\nTraining final model...")

    pipeline.fit(
        X_train,
        y_train,
    )

    print("Final model training completed.")

    return pipeline


# ============================================================
# Save final model and metadata
# ============================================================

def save_final_model(
    pipeline: Pipeline,
    selection: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> None:
    """Save the complete pipeline and training metadata."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = OUTPUT_DIR / "final_model.joblib"

    # Save preprocessing and classifier together.
    joblib.dump(
        pipeline,
        model_path,
    )

    metadata = {
        "model_name": selection["selected_model"],
        "training_samples": int(len(X_train)),
        "number_of_input_features": int(X_train.shape[1]),
        "target_column": TARGET_COLUMN,
        "selection_metric": selection["selection_metric"],
        "mean_validation_accuracy": selection[
            "mean_validation_accuracy"
        ],
        "std_validation_accuracy": selection[
            "std_validation_accuracy"
        ],
        "model_parameters": selection["parameters"],
        "training_scope": "Complete original training partition",
        "test_set_used": False,
        "model_file": model_path.name,
    }

    metadata_path = OUTPUT_DIR / "training_metadata.json"

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    print(f"\nFinal model saved to: {model_path}")
    print(f"Training metadata saved to: {metadata_path}")


# ============================================================
# Main execution
# ============================================================

def main() -> None:
    """Execute the final model training workflow."""

    print("\nCUSTOMER CHURN - FINAL MODEL TRAINING")
    print("=" * 65)

    # 1. Configure MLflow.
    configure_mlflow()

    # 2. Load selected model configuration.
    selection = load_model_selection()

    # 3. Load complete original training partition.
    X_train, y_train = load_training_data()

    # 4. Build final pipeline.
    pipeline = build_final_pipeline(
        parameters=selection["parameters"],
        feature_columns=X_train.columns.tolist(),
    )

    # 5. Start MLflow run and train.
    with mlflow.start_run(
        run_name="Logistic_Regression_Final_Training"
    ):

        # Log experiment parameters.
        mlflow.log_param(
            "model_name",
            selection["selected_model"],
        )

        mlflow.log_param(
            "training_samples",
            len(X_train),
        )

        mlflow.log_param(
            "training_strategy",
            "Full original training partition",
        )

        mlflow.log_param(
            "preprocessing",
            "ColumnTransformer inside Pipeline",
        )

        mlflow.log_param(
            "selection_metric",
            selection["selection_metric"],
        )

        # Log selected model parameters.
        mlflow.log_params(
            selection["parameters"]
        )

        # Log effective alpha used by Scikit-learn.
        regularization_c = selection["parameters"].get("C", 1.0)

        mlflow.log_param(
            "effective_alpha",
            1.0 / regularization_c,
        )

        # Log selection results.
        mlflow.log_metric(
            "selection_mean_validation_accuracy",
            selection["mean_validation_accuracy"],
        )

        mlflow.log_metric(
            "selection_std_validation_accuracy",
            selection["std_validation_accuracy"],
        )

        # Train on all original training samples.
        pipeline = train_final_model(
            pipeline=pipeline,
            X_train=X_train,
            y_train=y_train,
        )

        # Save locally.
        save_final_model(
            pipeline=pipeline,
            selection=selection,
            X_train=X_train,
            y_train=y_train,
        )

        # Log complete pipeline in MLflow using cloudpickle.
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="final_model",
            serialization_format="cloudpickle",
        )

        # Add experiment tags.
        mlflow.set_tag(
            "stage",
            "final_model_training",
        )

        mlflow.set_tag(
            "test_set_used",
            "false",
        )

    print("\n" + "=" * 65)
    print("FINAL MODEL TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"Selected model: {selection['selected_model']}")
    print(f"Training samples: {len(X_train)}")
    print(f"Model directory: {OUTPUT_DIR}")
    print(f"MLflow database: {MLFLOW_DB_PATH}")


if __name__ == "__main__":
    main()
