import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from mangum import Mangum

MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(os.path.dirname(__file__), "..", "models", "churn_model.joblib"))
model = joblib.load(MODEL_PATH)

app = FastAPI(title="Churn Prediction API")

class CustomerData(BaseModel):
    features: list[float]

@app.get("/")
def read_root():
    return {"message": "Churn Prediction API is running."}

@app.post("/predict")
def predict_churn(data: CustomerData):
    df = pd.DataFrame([data.features])
    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])
    return {
        "churn_prediction": prediction,
        "churn_probability": round(probability, 4)
    }

handler = Mangum(app, lifespan="off", api_gateway_base_path="/")