from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib

app = FastAPI()

# Load model
model = joblib.load("../models/tuned_model.pkl")

# Input validation
class InputData(BaseModel):
    cement_kg: float = Field(..., ge=200, le=500)
    water_ratio: float = Field(..., ge=0.3, le=0.6)
    aggregate_size_mm: float = Field(..., ge=5, le=25)
    curing_days: int = Field(..., ge=3, le=28)

# Health check
@app.get("/heartbeat")
def heartbeat():
    return {"status": "operational", "service": "CivilSpec API"}

# Prediction endpoint
@app.post("/infer")
def infer(data: InputData):
    input_data = [[
        data.cement_kg,
        data.water_ratio,
        data.aggregate_size_mm,
        data.curing_days
    ]]
    prediction = model.predict(input_data)[0]
    return {"prediction": float(prediction)}