
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# Project configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

INPUT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "probability_calibration"
    / "oof_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "risk_analysis"
)

N_SEGMENTS = 10


# ---------------------------------------------------------
# Main function
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("CHURN RISK SEGMENT ANALYSIS")
    print("=" * 65)

    # 1. Load OOF predictions
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"OOF predictions file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "training_row_index",
        "actual_churn",
        "churn_probability",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("OOF predictions file is empty.")

    if df["churn_probability"].isna().any():
        raise ValueError(
            "Churn probabilities contain missing values."
        )

    if not df["churn_probability"].between(0, 1).all():
        raise ValueError(
            "Churn probabilities must be between 0 and 1."
        )

    if not set(df["actual_churn"].unique()).issubset({0, 1}):
        raise ValueError(
            "Actual churn must contain only binary values 0 and 1."
        )

    # 2. General probability statistics
    probabilities = df["churn_probability"]

    print("\nDATASET SUMMARY")
    print("-" * 65)

    print(f"Total customers: {len(df)}")
    print(
        f"Actual churn prevalence: "
        f"{df['actual_churn'].mean():.4f}"
    )

    print("\nPROBABILITY DISTRIBUTION")
    print("-" * 65)

    print(
        probabilities.describe(
            percentiles=[
                0.10,
                0.25,
                0.50,
                0.75,
                0.90,
                0.95,
            ]
        ).to_string()
    )

    # 3. Create exploratory probability segments
    df["probability_segment"] = pd.qcut(
        df["churn_probability"],
        q=N_SEGMENTS,
        duplicates="drop",
    )

    segment_summary = (
        df.groupby(
            "probability_segment",
            observed=True,
        )
        .agg(
            customers=("actual_churn", "size"),
            churners=("actual_churn", "sum"),
            observed_churn_rate=("actual_churn", "mean"),
            mean_predicted_probability=(
                "churn_probability",
                "mean",
            ),
            min_probability=("churn_probability", "min"),
            max_probability=("churn_probability", "max"),
        )
        .reset_index()
    )

    segment_summary["non_churners"] = (
        segment_summary["customers"]
        - segment_summary["churners"]
    )

    # 4. Display segment analysis
    print("\nEXPLORATORY PROBABILITY SEGMENTS")
    print("-" * 65)

    display_columns = [
        "probability_segment",
        "customers",
        "churners",
        "non_churners",
        "observed_churn_rate",
        "mean_predicted_probability",
    ]

    print(
        segment_summary[display_columns].to_string(
            index=False,
            formatters={
                "observed_churn_rate": "{:.4f}".format,
                "mean_predicted_probability": "{:.4f}".format,
            },
        )
    )

    # 5. Save segment summary
    segment_path = (
        OUTPUT_DIR / "risk_segment_summary.csv"
    )

    segment_summary.to_csv(
        segment_path,
        index=False,
    )

    # 6. Plot probability distribution
    plt.figure(figsize=(9, 6))

    plt.hist(
        probabilities,
        bins=30,
        edgecolor="black",
        alpha=0.75,
    )

    plt.xlabel("Predicted churn probability")
    plt.ylabel("Number of customers")
    plt.title("Distribution of Out-of-fold Churn Probabilities")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    distribution_path = (
        OUTPUT_DIR / "probability_distribution.png"
    )

    plt.savefig(
        distribution_path,
        dpi=300,
    )

    plt.close()

    # 7. Plot observed churn rate by probability segment
    plt.figure(figsize=(10, 6))

    x_positions = np.arange(len(segment_summary))

    plt.plot(
        x_positions,
        segment_summary["observed_churn_rate"],
        marker="o",
        linewidth=2,
        label="Observed churn rate",
    )

    plt.plot(
        x_positions,
        segment_summary["mean_predicted_probability"],
        marker="s",
        linestyle="--",
        linewidth=2,
        label="Mean predicted probability",
    )

    plt.xticks(
        x_positions,
        [
            f"Segment {i + 1}"
            for i in range(len(segment_summary))
        ],
    )

    plt.xlabel("Probability segment (lowest to highest)")
    plt.ylabel("Churn probability / observed frequency")
    plt.title("Observed Churn Rate Across Probability Segments")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    segment_plot_path = (
        OUTPUT_DIR / "churn_rate_by_segment.png"
    )

    plt.savefig(
        segment_plot_path,
        dpi=300,
    )

    plt.close()

    # 8. Final output
    print("\nGENERATED FILES")
    print("-" * 65)

    print(f"- {segment_path}")
    print(f"- {distribution_path}")
    print(f"- {segment_plot_path}")

    print("\nRisk segment analysis completed successfully.")
    print("Note: The independent test set was not accessed.")


if __name__ == "__main__":
    main()
