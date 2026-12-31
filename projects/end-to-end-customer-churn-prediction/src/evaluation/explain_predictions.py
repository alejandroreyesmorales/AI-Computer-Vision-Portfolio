
import sys
from pathlib import Path

import joblib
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

BACKGROUND_SIZE = 100
RANDOM_STATE = 42
TOP_N_FEATURES = 5

LOW_RISK_UPPER_BOUND = 0.187
MEDIUM_RISK_UPPER_BOUND = 0.395


# ---------------------------------------------------------
# Load model and reference data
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

    if not hasattr(pipeline, "named_steps"):
        raise TypeError(
            "The loaded model must be a sklearn Pipeline."
        )

    required_steps = ["preprocessor", "classifier"]

    for step_name in required_steps:
        if step_name not in pipeline.named_steps:
            raise ValueError(
                f"Pipeline does not contain '{step_name}'."
            )

    return pipeline, X_train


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
                    f"'{transformed_name}' to an original column."
                )

            # Select the longest matching original column name.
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
# Explain individual customer
# ---------------------------------------------------------

def explain_customer(
    pipeline,
    preprocessor,
    explainer,
    feature_names,
    customer,
):

    if not isinstance(customer, pd.DataFrame):
        raise TypeError(
            "Customer input must be a pandas DataFrame."
        )

    if len(customer) != 1:
        raise ValueError(
            "Exactly one customer must be provided."
        )

    # Validate original feature columns.
    expected_columns = list(
        preprocessor.feature_names_in_
    )

    if list(customer.columns) != expected_columns:
        raise ValueError(
            "Customer columns do not match the model's "
            "expected feature columns and order."
        )

    # Transform customer using fitted preprocessing.
    customer_transformed = preprocessor.transform(customer)

    if hasattr(customer_transformed, "toarray"):
        customer_transformed = customer_transformed.toarray()

    # Predict churn probability.
    probability = pipeline.predict_proba(customer)[0, 1]
    prediction = int(pipeline.predict(customer)[0])

    # Calculate SHAP values.
    shap_values = explainer(customer_transformed)

    contributions = np.asarray(shap_values.values)

    if contributions.ndim != 2 or contributions.shape[0] != 1:
        raise ValueError(
            f"Unexpected SHAP output shape: {contributions.shape}"
        )

    contributions = contributions[0]

    if len(contributions) != len(feature_names):
        raise ValueError(
            "SHAP values and transformed feature names do not match."
        )

    # Check SHAP additive reconstruction against model log-odds.
    base_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    reconstructed_log_odds = (
        base_value + contributions.sum()
    )

    model_log_odds = float(
        pipeline.named_steps["classifier"].decision_function(
            customer_transformed
        )[0]
    )

    reconstruction_error = abs(
        reconstructed_log_odds - model_log_odds
    )

    if not np.isclose(
        reconstructed_log_odds,
        model_log_odds,
        atol=1e-5,
    ):
        raise ValueError(
            "SHAP additive reconstruction failed. "
            f"Error: {reconstruction_error:.8f}"
        )

    # Build transformed feature explanation.
    transformed_explanation = pd.DataFrame(
        {
            "transformed_feature": feature_names,
            "shap_value": contributions,
        }
    )

    # Map transformed features to original variables.
    feature_mapping = map_transformed_features(
        feature_names,
        customer.columns,
    )

    transformed_explanation["original_feature"] = (
        transformed_explanation["transformed_feature"]
        .map(feature_mapping)
    )

    # Group contributions by original feature.
    grouped_explanation = (
        transformed_explanation
        .groupby(
            "original_feature",
            as_index=False,
        )["shap_value"]
        .sum()
    )

    # Add original customer values.
    original_values = customer.iloc[0].to_dict()

    grouped_explanation["feature_value"] = (
        grouped_explanation["original_feature"]
        .map(original_values)
    )

    grouped_explanation["absolute_shap_value"] = (
        grouped_explanation["shap_value"].abs()
    )

    grouped_explanation = grouped_explanation.sort_values(
        "absolute_shap_value",
        ascending=False,
    )

    # Separate factors increasing and reducing churn risk.
    increases_risk = (
        grouped_explanation[
            grouped_explanation["shap_value"] > 0
        ]
        .sort_values(
            "shap_value",
            ascending=False,
        )
        .head(TOP_N_FEATURES)
    )

    reduces_risk = (
        grouped_explanation[
            grouped_explanation["shap_value"] < 0
        ]
        .sort_values(
            "shap_value",
            ascending=True,
        )
        .head(TOP_N_FEATURES)
    )

    # Determine risk level.
    if probability < LOW_RISK_UPPER_BOUND:
        risk_level = "Low"

    elif probability < MEDIUM_RISK_UPPER_BOUND:
        risk_level = "Medium"

    else:
        risk_level = "High"

    return {
        "probability": float(probability),
        "prediction": prediction,
        "risk_level": risk_level,
        "base_value": base_value,
        "model_log_odds": model_log_odds,
        "reconstructed_log_odds": float(
            reconstructed_log_odds
        ),
        "reconstruction_error": float(
            reconstruction_error
        ),
        "increases_risk": increases_risk,
        "reduces_risk": reduces_risk,
        "all_contributions": grouped_explanation,
    }


# ---------------------------------------------------------
# Display explanation
# ---------------------------------------------------------

def display_explanation(result):

    print("\n" + "=" * 70)
    print("INDIVIDUAL CUSTOMER CHURN EXPLANATION")
    print("=" * 70)

    print(
        f"\nChurn probability: "
        f"{result['probability']:.2%}"
    )

    print(f"Prediction: {result['prediction']}")
    print(f"Risk level: {result['risk_level']}")

    print("\nSHAP RECONSTRUCTION VALIDATION")
    print("-" * 70)

    print(f"Base value: {result['base_value']:.6f}")
    print(
        f"Model log-odds: "
        f"{result['model_log_odds']:.6f}"
    )
    print(
        f"Reconstructed log-odds: "
        f"{result['reconstructed_log_odds']:.6f}"
    )
    print(
        f"Absolute reconstruction error: "
        f"{result['reconstruction_error']:.10f}"
    )

    print("\nFACTORS INCREASING CHURN RISK")
    print("-" * 70)

    if result["increases_risk"].empty:
        print("No positive SHAP contributions.")

    else:
        for _, row in result["increases_risk"].iterrows():

            print(
                f"- {row['original_feature']}: "
                f"{row['feature_value']} "
                f"| SHAP: {row['shap_value']:+.4f}"
            )

    print("\nFACTORS REDUCING CHURN RISK")
    print("-" * 70)

    if result["reduces_risk"].empty:
        print("No negative SHAP contributions.")

    else:
        for _, row in result["reduces_risk"].iterrows():

            print(
                f"- {row['original_feature']}: "
                f"{row['feature_value']} "
                f"| SHAP: {row['shap_value']:+.4f}"
            )

    print("\nTOP CONTRIBUTING ORIGINAL FEATURES")
    print("-" * 70)

    print(
        result["all_contributions"][
            [
                "original_feature",
                "feature_value",
                "shap_value",
                "absolute_shap_value",
            ]
        ]
        .head(TOP_N_FEATURES)
        .to_string(index=False)
    )

    print("\nNote: SHAP contributions are expressed in log-odds.")


# ---------------------------------------------------------
# Main function
# ---------------------------------------------------------

def main():

    print("=" * 70)
    print("SHAP EXPLAINABILITY ANALYSIS")
    print("=" * 70)

    print("\nLoading final model and training data...")

    pipeline, X_train = load_model_and_data()

    print(f"Training records available: {len(X_train)}")

    print("\nBuilding SHAP explainer...")

    explainer, preprocessor, feature_names = (
        build_shap_explainer(
            pipeline,
            X_train,
        )
    )

    print(
        f"Background samples: "
        f"{min(BACKGROUND_SIZE, len(X_train))}"
    )

    print(f"Transformed features: {len(feature_names)}")
    print(f"Original features: {X_train.shape[1]}")

    # Initial demonstration using one training customer.
    customer = X_train.iloc[[0]].copy()

    print("\nExplaining one customer...")

    result = explain_customer(
        pipeline,
        preprocessor,
        explainer,
        feature_names,
        customer,
    )

    display_explanation(result)

    print("\nSHAP analysis completed successfully.")


if __name__ == "__main__":
    main()
