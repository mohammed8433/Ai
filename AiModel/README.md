# Car Price Prediction ML API

FastAPI service for the trained Gradient Boosting car-price model.

## Structure

```text
car-price-prediction-ml/
├── model/
│   ├── car_price_model.pkl
│   └── model_columns.pkl
├── src/
│   └── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

Copy your trained `car_price_model.pkl` and `model_columns.pkl` into `model/`.

## Run

Activate the AI environment:

```powershell
& "$env:USERPROFILE\.venvs\AI\Scripts\Activate.ps1"
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the API:

```powershell
python -m uvicorn src.app:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Prediction endpoint

`POST /predict`

Request:

```json
{
  "year": 2018,
  "present_price": 8.5,
  "driven_kms": 30000,
  "fuel_type": "Petrol",
  "selling_type": "Dealer",
  "transmission": "Manual",
  "owner": 0,
  "brand": "Toyota"
}
```

Response:

```json
{
  "predicted_price": 7.79
}
```

The exact prediction depends on the saved model.

## Integration

```text
Frontend
   ↓
Backend
   ↓ POST /predict
FastAPI ML Service
   ↓
Saved Gradient Boosting Model
   ↓
predicted_price
   ↓
Backend
   ↓
Frontend
```

The backend only needs the API URL, endpoint, request JSON, and response JSON. It does not need to retrain the model.

## GitHub

Recommended repository contents:

```text
src/
model/
requirements.txt
README.md
.gitignore
```

Do not commit passwords, API keys, `.env`, or private data.
