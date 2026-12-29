
import sys
import json
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main():

    # Load processed data.
    X_train = joblib.load(PROCESSED_DIR / "X_train.joblib")
    X_test = joblib.load(PROCESSED_DIR / "X_test.joblib")

    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv")

    preprocessor = joblib.load(
        PROCESSED_DIR / "preprocessor.joblib"
    )

    with open(
        PROCESSED_DIR / "metadata.json",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    # Validate dimensions.
    assert X_train.shape == (5634, 45)
    assert X_test.shape == (1409, 45)
    assert len(y_train) == 5634
    assert len(y_test) == 1409

    # Validate target values.
    assert set(y_train["Churn"].unique()).issubset({0, 1})
    assert set(y_test["Churn"].unique()).issubset({0, 1})

    print("\n========== DATA VALIDATION ==========")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)
    print("Preprocessor:", type(preprocessor).__name__)
    print("Metadata:", metadata)
    print("\nAll validations passed!")
    print("=====================================")


if __name__ == "__main__":
    main()
