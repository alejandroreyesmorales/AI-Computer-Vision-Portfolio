
from pathlib import Path
import shutil

import kagglehub


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_ID = "blastchar/telco-customer-churn"
EXPECTED_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def download_dataset() -> Path:
    """Download the IBM Telco Customer Churn dataset from Kaggle."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Telco Customer Churn dataset...")

    downloaded_path = Path(
        kagglehub.dataset_download(DATASET_ID)
    )

    source_file = downloaded_path / EXPECTED_FILENAME

    if not source_file.exists():
        available_files = list(downloaded_path.rglob("*.csv"))

        if len(available_files) == 1:
            source_file = available_files[0]
        else:
            raise FileNotFoundError(
                f"Expected dataset file not found in {downloaded_path}. "
                f"Available CSV files: {available_files}"
            )

    destination = RAW_DATA_DIR / EXPECTED_FILENAME

    if source_file.resolve() != destination.resolve():
        shutil.copy2(source_file, destination)

    print(f"Dataset successfully downloaded to: {destination}")
    print(f"File size: {destination.stat().st_size / 1024:.2f} KB")

    return destination


if __name__ == "__main__":
    download_dataset()
