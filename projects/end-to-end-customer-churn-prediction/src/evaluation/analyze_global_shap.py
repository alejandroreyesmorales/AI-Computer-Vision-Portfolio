
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from sklearn.utils import check_random_state


# ---------------------------------------------------------
# Project configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "shap_analysis"
)

BACKGROUND_SIZE = 100
EXPLANATION_SAMPLE_SIZE = 1000
RANDOM_STATE = 42


# ---------------------------------------------------------
# Load model and training data
# ---------------------------------------------------------

def load_model_and_data():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Final model not found: {MODEL_PATH}"
        )

    if not TRAIN_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found: {TRAIN_DATA_PATH}"
        )

    pipeline = joblib.load(MODEL_PATH)
    X_train = joblib.load(TRAIN_DATA_PATH)

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError(
            "Training features must be a pandas DataFrame."
        )

    if "preprocessor" not in pipeline.named_steps:
        raise ValueError(
            "Pipeline does not contain a preprocessor step."
        )

    if "classifier" not in pipeline.named_steps:
        raise ValueError(
            "Pipeline does not contain a classifier step."
        )

    return pipeline, X_train


# ---------------------------------------------------------
# Map transformed features to original features
# ---------------------------------------------------------

def map_transformed_features(feature_names, original_columns):

    mapping = {}

    for transformed_name in feature_names:

        if transformed_name.startswith("numeric__"):

            original_name = transformed_name.replace(
                "numeric__",
                "",
                1,
            )

        elif transformed_name.startswith("categorical__"):

            encoded_name = transformed_name.replace(
                "categorical__",
                "",
                1,
            )

            matching_columns = [
                column
                for column in original_columns
                if encoded_name.startswith(f"{column}_")
            ]

            if not matching_columns:
                raise ValueError(
                    "Could not map transformed feature "
                    f"'{transformed_name}'."
                )

            original_name = max(
                matching_columns,
                key=len,
            )

        else:
            raise ValueError(
                f"Unknown transformed feature: {transformed_name}"
            )

        mapping[transformed_name] = original_name

    return mapping


# ---------------------------------------------------------
# Build SHAP explainer
# ---------------------------------------------------------

def build_shap_explainer(pipeline, X_train):

    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["classifier"]

    if not hasattr(estimator, "coef_"):
        raise TypeError(
            "The selected estimator does not expose coefficients."
        )

    random_state = check_random_state(RANDOM_STATE)

    background_size = min(
        BACKGROUND_SIZE,
        len(X_train),
    )

    background_indices = random_state.choice(
        len(X_train),
        size=background_size,
        replace=False,
    )

    X_background = X_train.iloc[background_indices]

    background_transformed = preprocessor.transform(
        X_background
    )

    feature_names = preprocessor.get_feature_names_out()

    if hasattr(background_transformed, "toarray"):
        background_transformed = (
            background_transformed.toarray()
        )

    explainer = shap.LinearExplainer(
        estimator,
        background_transformed,
        feature_names=feature_names,
    )

    return explainer, preprocessor, feature_names


# ---------------------------------------------------------
# Calculate global SHAP values
# ---------------------------------------------------------

def calculate_global_shap(
    X_train,
    preprocessor,
    explainer,
    feature_names,
):

    random_state = check_random_state(RANDOM_STATE)

    sample_size = min(
        EXPLANATION_SAMPLE_SIZE,
        len(X_train),
    )

    sample_indices = random_state.choice(
        len(X_train),
        size=sample_size,
        replace=False,
    )

    X_sample = X_train.iloc[sample_indices].copy()

    X_transformed = preprocessor.transform(X_sample)

    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    print(
        f"Calculating SHAP values for "
        f"{sample_size} customers..."
    )

    shap_values = explainer(X_transformed)

    values = np.asarray(shap_values.values)

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    if values.shape[1] != len(feature_names):
        raise ValueError(
            "SHAP values and transformed feature names do not match."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "SHAP values contain non-finite values."
        )

    return X_sample, X_transformed, values


# ---------------------------------------------------------
# Aggregate SHAP contributions by original feature
# ---------------------------------------------------------

def aggregate_global_importance(
    shap_values,
    feature_names,
    original_columns,
):

    feature_mapping = map_transformed_features(
        feature_names,
        original_columns,
    )

    transformed_explanation = pd.DataFrame(
        shap_values,
        columns=feature_names,
    )

    grouped_values = pd.DataFrame(index=transformed_explanation.index)

    for original_name in original_columns:

        related_features = [
            transformed_name
            for transformed_name, mapped_name
            in feature_mapping.items()
            if mapped_name == original_name
        ]

        if not related_features:
            raise ValueError(
                f"No transformed features found for {original_name}."
            )

        # Sum contributions belonging to the same original feature.
        grouped_values[original_name] = (
            transformed_explanation[related_features].sum(axis=1)
        )

    # Global importance: mean absolute grouped SHAP contribution.
    importance = pd.DataFrame(
        {
            "feature": grouped_values.columns,
            "mean_absolute_shap": (
                grouped_values.abs().mean(axis=0).values
            ),
            "mean_shap": (
                grouped_values.mean(axis=0).values
            ),
        }
    )

    importance = importance.sort_values(
        "mean_absolute_shap",
        ascending=False,
    ).reset_index(drop=True)

    importance["rank"] = (
        np.arange(1, len(importance) + 1)
    )

    return importance, grouped_values


# ---------------------------------------------------------
# Save global SHAP summary plot
# ---------------------------------------------------------

def save_summary_plot(
    shap_values,
    X_transformed,
    feature_names,
):

    plt.figure(figsize=(11, 8))

    shap.summary_plot(
        shap_values,
        features=X_transformed,
        feature_names=feature_names,
        max_display=20,
        show=False,
    )

    plt.title(
        "Global SHAP Summary",
        pad=15,
    )

    plt.tight_layout()

    plot_path = (
        OUTPUT_DIR / "shap_global_summary.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return plot_path


# ---------------------------------------------------------
# Save original-feature importance plot
# ---------------------------------------------------------

def save_importance_plot(importance):

    plot_data = importance.sort_values(
        "mean_absolute_shap",
        ascending=True,
    )

    plt.figure(figsize=(10, 8))

    plt.barh(
        plot_data["feature"],
        plot_data["mean_absolute_shap"],
        edgecolor="black",
    )

    plt.xlabel("Mean absolute grouped SHAP value")
    plt.ylabel("Original feature")
    plt.title("Global Feature Importance (19 Original Features)")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    plot_path = (
        OUTPUT_DIR / "shap_global_importance.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return plot_path


# ---------------------------------------------------------
# Main function
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("GLOBAL SHAP ANALYSIS")
    print("=" * 70)

    # 1. Load model and training data.
    print("\nLoading final model and training data...")

    pipeline, X_train = load_model_and_data()

    print(f"Training records: {len(X_train)}")
    print(f"Original features: {X_train.shape[1]}")

    # 2. Build explainer.
    print("\nBuilding SHAP explainer...")

    explainer, preprocessor, feature_names = (
        build_shap_explainer(
            pipeline,
            X_train,
        )
    )

    print(f"Background samples: {BACKGROUND_SIZE}")
    print(f"Transformed features: {len(feature_names)}")

    # 3. Calculate SHAP values.
    X_sample, X_transformed, shap_values = (
        calculate_global_shap(
            X_train,
            preprocessor,
            explainer,
            feature_names,
        )
    )

    # 4. Aggregate transformed features into original features.
    importance, grouped_values = (
        aggregate_global_importance(
            shap_values,
            feature_names,
            X_train.columns,
        )
    )

    # 5. Save numerical results.
    csv_path = (
        OUTPUT_DIR / "shap_global_importance.csv"
    )

    importance.to_csv(
        csv_path,
        index=False,
    )

    # 6. Save plots.
    summary_plot_path = save_summary_plot(
        shap_values,
        X_transformed,
        feature_names,
    )

    importance_plot_path = save_importance_plot(
        importance
    )

    # 7. Display results.
    print("\nGLOBAL FEATURE IMPORTANCE")
    print("-" * 70)

    print(
        importance.to_string(
            index=False,
            formatters={
                "mean_absolute_shap": "{:.6f}".format,
                "mean_shap": "{:+.6f}".format,
            },
        )
    )

    print("\nANALYSIS SUMMARY")
    print("-" * 70)

    print(f"Customers explained: {len(X_sample)}")
    print(f"Original features: {len(importance)}")
    print(f"Transformed features: {len(feature_names)}")

    print("\nGENERATED FILES")
    print("-" * 70)

    print(f"- {csv_path}")
    print(f"- {summary_plot_path}")
    print(f"- {importance_plot_path}")

    print("\nGlobal SHAP analysis completed successfully.")
    print("Note: Only training data was used.")


if __name__ == "__main__":
    main()
