
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict


# ---------------------------------------------------------
# Project configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.model_selection import (
    RANDOM_STATE,
    N_SPLITS,
    build_model_pipeline,
    load_training_data,
    MODEL_CONFIGS,
)


MODEL_NAME = "Logistic_Regression"
N_BINS = 10

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "probability_calibration"


# ---------------------------------------------------------
# Main function
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PROBABILITY CALIBRATION ANALYSIS")
    print("=" * 65)

    # 1. Load training data only
    X_train, y_train = load_training_data()

    y_train = np.asarray(y_train).ravel()

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Training churn prevalence: {y_train.mean():.4f}")

    # 2. Build the selected model pipeline
    estimator = MODEL_CONFIGS[MODEL_NAME]["model"]

    pipeline = build_model_pipeline(
        estimator,
        X_train.columns,
    )

    # 3. Generate out-of-fold probabilities
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    print("\nGenerating out-of-fold probabilities...")

    oof_probabilities = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    # 4. Validate probabilities
    if not np.isfinite(oof_probabilities).all():
        raise ValueError(
            "OOF probabilities contain non-finite values."
        )

    if (
        (oof_probabilities < 0)
        | (oof_probabilities > 1)
    ).any():
        raise ValueError(
            "OOF probabilities are outside [0, 1]."
        )

    # 5. Calculate calibration metrics
    brier_score = brier_score_loss(
        y_train,
        oof_probabilities,
    )

    cross_entropy = log_loss(
        y_train,
        oof_probabilities,
        labels=[0, 1],
    )

    baseline_probability = np.full(
        shape=len(y_train),
        fill_value=y_train.mean(),
        dtype=float,
    )

    baseline_brier_score = brier_score_loss(
        y_train,
        baseline_probability,
    )

    # 6. Generate calibration curve
    observed_fraction, mean_predicted_probability = (
        calibration_curve(
            y_train,
            oof_probabilities,
            n_bins=N_BINS,
            strategy="quantile",
        )
    )

    # 7. Save OOF predictions for subsequent risk analysis
    oof_results = pd.DataFrame(
        {
            "training_row_index": X_train.index,
            "actual_churn": y_train,
            "churn_probability": oof_probabilities,
        }
    )

    oof_path = OUTPUT_DIR / "oof_predictions.csv"

    oof_results.to_csv(
        oof_path,
        index=False,
    )

    # 8. Save calibration metrics
    metrics = {
        "model": MODEL_NAME,
        "evaluation_method": "Out-of-fold predictions",
        "cross_validation": {
            "method": "StratifiedKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
        },
        "n_samples": int(len(y_train)),
        "churn_prevalence": float(y_train.mean()),
        "n_bins": N_BINS,
        "bin_strategy": "quantile",
        "brier_score": float(brier_score),
        "baseline_brier_score": float(
            baseline_brier_score
        ),
        "log_loss": float(cross_entropy),
    }

    metrics_path = (
        OUTPUT_DIR / "calibration_metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
        )

    # 9. Plot calibration curve
    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    plt.plot(
        mean_predicted_probability,
        observed_fraction,
        marker="o",
        linewidth=2,
        label="Logistic Regression",
    )

    plt.xlabel("Mean predicted churn probability")
    plt.ylabel("Observed churn frequency")
    plt.title("Out-of-fold Probability Calibration")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plot_path = (
        OUTPUT_DIR / "calibration_curve.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
    )

    plt.close()

    # 10. Display results
    print("\n" + "=" * 65)
    print("CALIBRATION RESULTS")
    print("=" * 65)

    print(f"Brier Score:          {brier_score:.4f}")
    print(
        f"Baseline Brier Score: {baseline_brier_score:.4f}"
    )
    print(f"Log Loss:             {cross_entropy:.4f}")

    print("\nGenerated files:")
    print(f"- {oof_path}")
    print(f"- {metrics_path}")
    print(f"- {plot_path}")

    print("\nCalibration analysis completed successfully.")
    print("Note: The independent test set was not accessed.")


if __name__ == "__main__":
    main()
