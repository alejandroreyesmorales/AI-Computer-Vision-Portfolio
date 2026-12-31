
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI

from api.schemas import (
    CustomerInput,
    ChurnPredictionResponse,
    HealthResponse,
    SHAPFactor,
)

from src.evaluation.explain_predictions import (
    load_model_and_data,
    build_shap_explainer,
    explain_customer,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and SHAP explainer once at startup."""

    print("Loading churn prediction model...")

    pipeline, X_train = load_model_and_data()

    print("Building SHAP explainer...")

    explainer, preprocessor, feature_names = (
        build_shap_explainer(
            pipeline,
            X_train,
        )
    )

    app.state.pipeline = pipeline
    app.state.preprocessor = preprocessor
    app.state.explainer = explainer
    app.state.feature_names = feature_names

    print("Model and SHAP explainer loaded successfully.")

    yield

    print("Shutting down churn prediction API...")


app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Machine learning API for customer churn prediction "
        "with SHAP-based explainability."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
)
def health_check():
    """Check API and model availability."""

    model_loaded = hasattr(app.state, "pipeline")

    return HealthResponse(
        status="healthy",
        model_loaded=model_loaded,
    )


@app.post(
    "/predict",
    response_model=ChurnPredictionResponse,
    tags=["Prediction"],
)
def predict_churn(customer: CustomerInput):
    """Predict customer churn and explain the result."""

    # Convert validated input into a DataFrame.
    customer_data = pd.DataFrame(
        [customer.model_dump()]
    )

    # Preserve the exact feature order expected by the model.
    expected_columns = list(
        app.state.preprocessor.feature_names_in_
    )

    customer_data = customer_data[expected_columns]

    # Generate prediction and SHAP explanation.
    result = explain_customer(
        pipeline=app.state.pipeline,
        preprocessor=app.state.preprocessor,
        explainer=app.state.explainer,
        feature_names=app.state.feature_names,
        customer=customer_data,
    )

    # Convert increasing-risk factors.
    factors_increasing = [
        SHAPFactor(
            feature=row["original_feature"],
            value=str(row["feature_value"]),
            shap_value=float(row["shap_value"]),
            direction="increases",
        )
        for _, row in result["increases_risk"].iterrows()
    ]

    # Convert reducing-risk factors.
    factors_reducing = [
        SHAPFactor(
            feature=row["original_feature"],
            value=str(row["feature_value"]),
            shap_value=float(row["shap_value"]),
            direction="reduces",
        )
        for _, row in result["reduces_risk"].iterrows()
    ]

    return ChurnPredictionResponse(
        churn_probability=result["probability"],
        prediction=result["prediction"],
        risk_level=result["risk_level"],
        factors_increasing_risk=factors_increasing,
        factors_reducing_risk=factors_reducing,
    )
