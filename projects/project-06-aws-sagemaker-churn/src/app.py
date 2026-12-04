import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# 1. Cargar el modelo
# La ruta asume que ejecutaremos Uvicorn desde la raíz del proyecto 06
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "churn_model.joblib")
model = joblib.load(MODEL_PATH)

# 2. Inicializar FastAPI
app = FastAPI(title="Churn Prediction API")

# 3. Definir el esquema de entrada (lo que el usuario enviará por JSON)
class CustomerData(BaseModel):
    features: list[float] # Una lista de números (las 19 características)

@app.get("/")
def read_root():
    return {"message": "Churn Prediction API is running. Go to /docs to test."}

# 4. El endpoint de predicción
@app.post("/predict")
def predict_churn(data: CustomerData):
    # Convertir la lista a un DataFrame (que es lo que espera el modelo)
    df = pd.DataFrame([data.features])
    
    # Predecir
    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])
    
    return {
        "churn_prediction": prediction, # 0 = se queda, 1 = se va
        "churn_probability": round(probability, 4)
    }

    from mangum import Mangum

# Este es el "envoltorio" que AWS Lambda usará en la nube
handler = Mangum(app)