
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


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

# Initial risk thresholds derived from exploratory OOF segments.
LOW_RISK_UPPER_BOUND = 0.187
MEDIUM_RISK_UPPER_BOUND = 0.395


# ---------------------------------------------------------
# Main function
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("CUSTOMER CHURN RISK PROFILE")
    print("=" * 65)

    # 1. Load out-of-fold predictions
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"OOF predictions file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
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

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Required columns contain missing values."
        )

    if not df["churn_probability"].between(0, 1).all():
        raise ValueError(
            "Churn probabilities must be between 0 and 1."
        )

    if not df["actual_churn"].isin([0, 1]).all():
        raise ValueError(
            "Actual churn must contain only 0 and 1."
        )

    # 2. Assign risk levels
    df["risk_level"] = pd.cut(
        df["churn_probability"],
        bins=[
            0.0,
            LOW_RISK_UPPER_BOUND,
            MEDIUM_RISK_UPPER_BOUND,
            1.0,
        ],
        labels=[
            "Low",
            "Medium",
            "High",
        ],
        right=False,
        include_lowest=True,
    )

    if df["risk_level"].isna().any():
        raise ValueError(
            "Some customers could not be assigned a risk level."
        )

    # 3. Calculate risk profile statistics
    total_customers = len(df)
    overall_churn_rate = df["actual_churn"].mean()

    risk_profile = (
        df.groupby(
            "risk_level",
            observed=False,
        )
        .agg(
            customers=("actual_churn", "size"),
            churners=("actual_churn", "sum"),
            mean_predicted_probability=(
                "churn_probability",
                "mean",
            ),
            observed_churn_rate=("actual_churn", "mean"),
            minimum_probability=("churn_probability", "min"),
            maximum_probability=("churn_probability", "max"),
        )
        .reset_index()
    )

    risk_profile["non_churners"] = (
        risk_profile["customers"]
        - risk_profile["churners"]
    )

    risk_profile["customer_percentage"] = (
        risk_profile["customers"]
        / total_customers
        * 100
    )

    risk_profile["churner_percentage"] = (
        risk_profile["churners"]
        / total_customers
        * 100
    )

    risk_profile["churn_rate_lift"] = (
        risk_profile["observed_churn_rate"]
        / overall_churn_rate
    )

    # 4. Add threshold descriptions
    threshold_descriptions = {
        "Low": f"< {LOW_RISK_UPPER_BOUND:.3f}",
        "Medium": (
            f">= {LOW_RISK_UPPER_BOUND:.3f} and "
            f"< {MEDIUM_RISK_UPPER_BOUND:.3f}"
        ),
        "High": f">= {MEDIUM_RISK_UPPER_BOUND:.3f}",
    }

    risk_profile["probability_threshold"] = (
        risk_profile["risk_level"]
        .astype(str)
        .map(threshold_descriptions)
    )

    # 5. Validate totals
    if risk_profile["customers"].sum() != total_customers:
        raise ValueError(
            "Risk segment customer counts do not match total."
        )

    if risk_profile["churners"].sum() != df["actual_churn"].sum():
        raise ValueError(
            "Risk segment churner counts do not match total."
        )

    # 6. Save risk profile summary
    summary_path = (
        OUTPUT_DIR / "risk_profile_summary.csv"
    )

    risk_profile.to_csv(
        summary_path,
        index=False,
    )

    # 7. Save metadata and methodology
    metadata = {
        "analysis": "Customer churn risk profile",
        "source": "Out-of-fold training predictions",
        "total_customers": int(total_customers),
        "overall_churn_rate": float(overall_churn_rate),
        "risk_thresholds": {
            "low": {
                "minimum": 0.0,
                "maximum_exclusive": LOW_RISK_UPPER_BOUND,
            },
            "medium": {
                "minimum_inclusive": LOW_RISK_UPPER_BOUND,
                "maximum_exclusive": MEDIUM_RISK_UPPER_BOUND,
            },
            "high": {
                "minimum_inclusive": MEDIUM_RISK_UPPER_BOUND,
                "maximum": 1.0,
            },
        },
        "threshold_rationale": (
            "Initial thresholds derived from exploratory "
            "out-of-fold probability segments. The boundaries "
            "were selected near observed segment boundaries "
            "to distinguish low, intermediate, and elevated "
            "churn risk."
        ),
        "limitations": [
            "Thresholds are exploratory and based on training OOF predictions.",
            "Independent test-set segment validation has not been performed.",
            "Thresholds have not been optimized using business costs or retention benefits.",
        ],
    }

    metadata_path = (
        OUTPUT_DIR / "risk_profile_metadata.json"
    )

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

    # 8. Plot observed churn rate by risk level
    plt.figure(figsize=(8, 6))

    risk_labels = (
        risk_profile["risk_level"].astype(str)
    )

    observed_rates = (
        risk_profile["observed_churn_rate"] * 100
    )

    plt.bar(
        risk_labels,
        observed_rates,
        edgecolor="black",
    )

    plt.axhline(
        overall_churn_rate * 100,
        linestyle="--",
        label=(
            f"Overall churn rate "
            f"({overall_churn_rate:.1%})"
        ),
    )

    plt.xlabel("Risk level")
    plt.ylabel("Observed churn rate (%)")
    plt.title("Observed Churn Rate by Risk Level")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plot_path = (
        OUTPUT_DIR / "risk_profile_churn_rates.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
    )

    plt.close()

    # 9. Display results
    print("\nRISK THRESHOLDS")
    print("-" * 65)

    print(f"Low Risk:    < {LOW_RISK_UPPER_BOUND:.3f}")
    print(
        f"Medium Risk: >= {LOW_RISK_UPPER_BOUND:.3f} "
        f"and < {MEDIUM_RISK_UPPER_BOUND:.3f}"
    )
    print(f"High Risk:   >= {MEDIUM_RISK_UPPER_BOUND:.3f}")

    print("\nRISK PROFILE RESULTS")
    print("-" * 65)

    display_columns = [
        "risk_level",
        "customers",
        "churners",
        "non_churners",
        "customer_percentage",
        "observed_churn_rate",
        "mean_predicted_probability",
        "churn_rate_lift",
    ]

    print(
        risk_profile[display_columns].to_string(
            index=False,
            formatters={
                "customer_percentage": "{:.2f}%".format,
                "observed_churn_rate": "{:.2%}".format,
                "mean_predicted_probability": "{:.2%}".format,
                "churn_rate_lift": "{:.2f}x".format,
            },
        )
    )

    print("\nVALIDATION")
    print("-" * 65)
    print(f"Total customers: {total_customers}")
    print(f"Overall churn rate: {overall_churn_rate:.2%}")
    print(
        "Customer counts match: "
        f"{risk_profile['customers'].sum() == total_customers}"
    )

    print("\nGENERATED FILES")
    print("-" * 65)
    print(f"- {summary_path}")
    print(f"- {metadata_path}")
    print(f"- {plot_path}")

    print("\nRisk profile analysis completed successfully.")
    print("Note: The independent test set was not accessed.")


if __name__ == "__main__":
    main()
