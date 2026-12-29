
import sys
from pathlib import Path

import joblib

# Add project root to Python module search path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import (
    load_dataset,
    prepare_data,
    save_preprocessed_data,
)


# ============================================================
# Configuration
# ============================================================

DATA_PATH = Path(
    "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

OUTPUT_DIR = Path("data/processed")


# ============================================================
# Main
# ============================================================

def main():

    print("\nLoading dataset...")

    df = load_dataset(DATA_PATH)

    print(f"Original dataset shape: {df.shape}")

    print("\nPreparing data...")

    (
        X_train_raw,
        X_test_raw,
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
    ) = prepare_data(df)

    print("\nData split summary:")
    print(f"Raw X_train: {X_train_raw.shape}")
    print(f"Raw X_test: {X_test_raw.shape}")
    print(f"Processed X_train: {X_train.shape}")
    print(f"Processed X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test: {y_test.shape}")

    print("\nSaving processed data and artifacts...")

    save_preprocessed_data(
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        output_dir=OUTPUT_DIR,
    )

    # ========================================================
    # Verify saved raw datasets
    # ========================================================

    print("\nVerifying saved raw datasets...")

    X_train_raw_saved = joblib.load(
        OUTPUT_DIR / "X_train_raw.joblib"
    )

    X_test_raw_saved = joblib.load(
        OUTPUT_DIR / "X_test_raw.joblib"
    )

    assert X_train_raw_saved.shape == X_train_raw.shape
    assert X_test_raw_saved.shape == X_test_raw.shape

    assert X_train_raw_saved.index.equals(X_train_raw.index)
    assert X_test_raw_saved.index.equals(X_test_raw.index)

    print("Raw training and test datasets verified successfully.")

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()
