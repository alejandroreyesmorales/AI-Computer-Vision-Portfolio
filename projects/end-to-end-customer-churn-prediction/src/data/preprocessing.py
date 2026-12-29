
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# Configuration
# ============================================================

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# Load dataset
# ============================================================

def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Load and validate the Telco Customer Churn dataset."""

    df = pd.read_csv(file_path)

    required_columns = (
        NUMERIC_FEATURES
        + [ID_COLUMN, TARGET_COLUMN]
    )

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    return df


# ============================================================
# Data cleaning
# ============================================================

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset before splitting."""

    df = df.copy()

    # Convert TotalCharges to numeric.
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce",
    )

    # Encode target variable.
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map(
        {"No": 0, "Yes": 1}
    )

    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Unexpected values found in Churn.")

    return df


# ============================================================
# Build preprocessing pipeline
# ============================================================

def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Build a reusable preprocessing pipeline."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor


# ============================================================
# Prepare data
# ============================================================

def prepare_data(df: pd.DataFrame) -> tuple:
    """
    Split data and prepare raw and transformed feature matrices.

    Raw data is preserved for cross-validation, allowing each fold
    to fit its own preprocessing transformations independently.
    """

    df = clean_dataset(df)

    # Separate features and target.
    X = df.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Identify categorical features.
    categorical_features = [
        column
        for column in X.columns
        if column not in NUMERIC_FEATURES
    ]

    # Split dataset using stratification.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Build preprocessing pipeline.
    preprocessor = build_preprocessor(
        numeric_features=NUMERIC_FEATURES,
        categorical_features=categorical_features,
    )

    # Fit only on the complete training set for final artifacts.
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    return (
        X_train.copy(),
        X_test.copy(),
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessor,
    )


# ============================================================
# Save preprocessed data and artifacts
# ============================================================

def save_preprocessed_data(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    X_train,
    X_test,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
    output_dir: str | Path = "data/processed",
) -> None:
    """Save raw and transformed datasets and preprocessing artifacts."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save raw feature matrices.
    joblib.dump(
        X_train_raw,
        output_dir / "X_train_raw.joblib",
    )

    joblib.dump(
        X_test_raw,
        output_dir / "X_test_raw.joblib",
    )

    # Save transformed feature matrices.
    joblib.dump(
        X_train,
        output_dir / "X_train.joblib",
    )

    joblib.dump(
        X_test,
        output_dir / "X_test.joblib",
    )

    # Save target variables.
    y_train.to_csv(
        output_dir / "y_train.csv",
        index=False,
        header=True,
    )

    y_test.to_csv(
        output_dir / "y_test.csv",
        index=False,
        header=True,
    )

    # Save fitted preprocessor.
    joblib.dump(
        preprocessor,
        output_dir / "preprocessor.joblib",
    )

    # Save transformed feature names.
    feature_names = preprocessor.get_feature_names_out().tolist()

    with open(
        output_dir / "feature_names.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(feature_names, file, indent=4)

    # Save reproducibility metadata.
    metadata = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "training_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "number_of_features": int(X_train.shape[1]),
        "training_target_distribution": {
            str(k): float(v)
            for k, v in y_train.value_counts(normalize=True).items()
        },
        "test_target_distribution": {
            str(k): float(v)
            for k, v in y_test.value_counts(normalize=True).items()
        },
    }

    with open(
        output_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print(f"\nPreprocessed artifacts saved to: {output_dir}")
