
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerInput(BaseModel):
    """Input data required to predict customer churn."""

    model_config = ConfigDict(extra="forbid")

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class SHAPFactor(BaseModel):
    """Contribution of an original feature to the prediction."""

    feature: str
    value: str
    shap_value: float
    direction: Literal["increases", "reduces"]


class ChurnPredictionResponse(BaseModel):
    """Complete churn prediction response."""

    churn_probability: float = Field(ge=0, le=1)
    prediction: int = Field(ge=0, le=1)
    risk_level: Literal["Low", "Medium", "High"]
    factors_increasing_risk: list[SHAPFactor]
    factors_reducing_risk: list[SHAPFactor]


class HealthResponse(BaseModel):
    """API health status."""

    status: Literal["healthy"]
    model_loaded: bool
