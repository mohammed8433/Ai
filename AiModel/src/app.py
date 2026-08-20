from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

app = FastAPI(
    title="Car Price Prediction API",
    description="ML API for predicting used car selling prices.",
    version="1.0.0"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"

model = joblib.load(MODEL_DIR / "car_price_model.pkl")
model_columns = joblib.load(MODEL_DIR / "model_columns.pkl")


class CarData(BaseModel):
    year: int = Field(..., ge=1900, le=2100)
    present_price: float = Field(..., gt=0)
    driven_kms: float = Field(..., ge=0)
    fuel_type: str
    selling_type: str
    transmission: str
    owner: int = Field(..., ge=0)
    brand: str


@app.get("/")
def home():
    return {"message": "Car Price Prediction API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(car_data: CarData):
    car = pd.DataFrame({
        "Year": [car_data.year],
        "Present_Price": [car_data.present_price],
        "Driven_kms": [car_data.driven_kms],
        "Fuel_Type": [car_data.fuel_type],
        "Selling_type": [car_data.selling_type],
        "Transmission": [car_data.transmission],
        "Owner": [car_data.owner],
        "Brand": [car_data.brand]
    })

    car["Car_Age"] = pd.Timestamp.now().year - car["Year"]
    car["Log_Driven_kms"] = np.log1p(car["Driven_kms"])
    car["Kms_Per_Year"] = car["Driven_kms"] / (car["Car_Age"] + 1)
    car["Price_Age"] = car["Present_Price"] / (car["Car_Age"] + 1)

    car = pd.get_dummies(car, drop_first=True)
    car = car.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(car)[0]

    return {"predicted_price": round(float(prediction), 2)}
