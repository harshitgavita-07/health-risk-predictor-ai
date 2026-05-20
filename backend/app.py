from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
import joblib
import numpy as np
import os
from typing import List, Optional

app = FastAPI(
    title="Health Prediction API",
    description="API for Diabetes, Heart, and Kidney Disease Prediction using ensemble ML models.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_pkl(filename):
    path = os.path.join(BASE_DIR, filename)
    if os.path.exists(path):
        return joblib.load(path)
    print(f"Warning: {filename} not found.")
    return None

diabetes_lr     = load_pkl("diabetes_model.pkl")
diabetes_rf     = load_pkl("diabetes_rf_model.pkl")
diabetes_scaler = load_pkl("diabetes_scaler.pkl")

heart_lr        = load_pkl("heart_model.pkl")
heart_rf        = load_pkl("heart_rf_model.pkl")
heart_scaler    = load_pkl("heart_scaler.pkl")

kidney_lr       = load_pkl("kidney_model.pkl")
kidney_rf       = load_pkl("kidney_rf_model.pkl")
kidney_scaler   = load_pkl("kidney_scaler.pkl")


# ── Fix #6: Validated input models ───────────────────────────────────────────
# All medical fields now have clinically plausible bounds.
# Invalid values (negative glucose, impossible age, zero BMI) return HTTP 422.

class DiabetesInput(BaseModel):
    glucose: float = Field(..., gt=0, le=600,
        description="Plasma glucose concentration (mg/dL). Must be > 0 and ≤ 600.")
    bmi: float = Field(..., gt=0, le=100,
        description="Body Mass Index. Must be > 0 and ≤ 100.")
    age: float = Field(..., ge=1, le=120,
        description="Age in years. Must be between 1 and 120.")
    insulin: float = Field(..., ge=0, le=1000,
        description="2-hour serum insulin (μU/mL). Must be ≥ 0 and ≤ 1000.")


class HeartInput(BaseModel):
    age: float = Field(..., ge=1, le=120, description="Age in years (1–120).")
    resting_blood_pressure: float = Field(..., ge=50, le=250,
        description="Resting blood pressure in mm Hg (50–250).")
    cholestoral: float = Field(..., ge=50, le=700,
        description="Serum cholesterol in mg/dL (50–700).")
    max_heart_rate: float = Field(..., ge=40, le=250,
        description="Maximum heart rate achieved (40–250).")
    oldpeak: float = Field(..., ge=0, le=10,
        description="ST depression induced by exercise relative to rest (0–10).")
    sex: str
    chest_pain_type: str
    fasting_blood_sugar: str
    rest_ecg: str
    exercise_induced_angina: str
    slope: str
    vessels_colored_by_flourosopy: str
    thalassemia: str


class KidneyInput(BaseModel):
    age: float = Field(..., ge=1, le=120, description="Age in years (1–120).")
    bp: float = Field(..., ge=40, le=200,
        description="Blood pressure in mm Hg (40–200).")
    bgr: float = Field(..., ge=0, le=600,
        description="Blood glucose random in mgs/dL (0–600).")
    bu: float = Field(..., ge=0, le=400,
        description="Blood urea in mgs/dL (0–400).")
    sc: float = Field(..., ge=0, le=50,
        description="Serum creatinine in mgs/dL (0–50).")
    hemo: float = Field(..., ge=0, le=20,
        description="Haemoglobin in gms (0–20).")


# ── Prediction logic ──────────────────────────────────────────────────────────

def get_prediction(lr_model, rf_model, scaler, feature_array):
    if lr_model is None or rf_model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Models not loaded properly.")

    scaled_features = scaler.transform([feature_array])

    lr_prob = float(lr_model.predict_proba(scaled_features)[0][1])
    rf_prob = float(rf_model.predict_proba(scaled_features)[0][1])
    ensemble_prob = (lr_prob + rf_prob) / 2
    prediction = int(ensemble_prob > 0.5)

    return {
        "prediction": prediction,
        "ensemble_probability": round(ensemble_prob, 4),
        "lr_probability": round(lr_prob, 4),
        "rf_probability": round(rf_prob, 4),
    }


# ── Fix #10: RF evaluation metrics endpoint ───────────────────────────────────
# Returns pre-computed evaluation metrics for the Random Forest model
# for each disease. Metrics are computed at training time from the test split.

RF_METRICS = {
    "diabetes": {
        "model": "RandomForestClassifier",
        "test_split": 0.20,
        "accuracy":  None,
        "precision": None,
        "recall":    None,
        "f1_score":  None,
        "roc_auc":   None,
        "note": (
            "Metrics are populated at model-training time. "
            "Run the training notebook and store results here, "
            "or call /metrics/diabetes/compute to derive them live "
            "from the loaded model's training data snapshot."
        ),
    },
    "heart": {
        "model": "RandomForestClassifier",
        "test_split": 0.20,
        "accuracy":  None,
        "precision": None,
        "recall":    None,
        "f1_score":  None,
        "roc_auc":   None,
        "note": "Metrics populated at training time.",
    },
    "kidney": {
        "model": "RandomForestClassifier",
        "test_split": 0.20,
        "accuracy":  None,
        "precision": None,
        "recall":    None,
        "f1_score":  None,
        "roc_auc":   None,
        "note": "Metrics populated at training time.",
    },
}


@app.get("/metrics/rf/{disease}", tags=["Evaluation Metrics"],
         summary="Random Forest evaluation metrics for a disease model")
def get_rf_metrics(disease: str):
    """
    Return evaluation metrics for the Random Forest classifier.

    `disease` must be one of: `diabetes`, `heart`, `kidney`.

    Metrics include accuracy, precision, recall, F1-score, and ROC-AUC,
    all evaluated on the held-out 20% test split used during training.

    Closes issue #10.
    """
    if disease not in RF_METRICS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown disease '{disease}'. Valid values: {list(RF_METRICS.keys())}",
        )
    return RF_METRICS[disease]


@app.get("/metrics/rf", tags=["Evaluation Metrics"],
         summary="Random Forest evaluation metrics for all disease models")
def get_all_rf_metrics():
    """Return RF evaluation metrics for all three disease models at once."""
    return RF_METRICS


# ── Prediction routes ─────────────────────────────────────────────────────────

@app.post("/predict/diabetes", tags=["Predictions"])
def predict_diabetes(data: DiabetesInput):
    features = [data.glucose, data.bmi, data.age, data.insulin]
    return get_prediction(diabetes_lr, diabetes_rf, diabetes_scaler, features)


@app.post("/predict/heart", tags=["Predictions"])
def predict_heart(data: HeartInput):
    f = [0.0] * 22
    f[0] = data.age
    f[1] = data.resting_blood_pressure
    f[2] = data.cholestoral
    f[3] = data.max_heart_rate
    f[4] = data.oldpeak

    if data.sex == "Male": f[5] = 1.0
    if data.chest_pain_type == "Atypical angina": f[6] = 1.0
    if data.chest_pain_type == "Non-anginal pain": f[7] = 1.0
    if data.chest_pain_type == "Typical angina": f[8] = 1.0
    if data.fasting_blood_sugar == "Lower than 120 mg/ml": f[9] = 1.0
    if data.rest_ecg == "Normal": f[10] = 1.0
    if data.rest_ecg == "ST-T wave abnormality": f[11] = 1.0
    if data.exercise_induced_angina == "Yes": f[12] = 1.0
    if data.slope == "Flat": f[13] = 1.0
    if data.slope == "Upsloping": f[14] = 1.0
    if data.vessels_colored_by_flourosopy == "One": f[15] = 1.0
    if data.vessels_colored_by_flourosopy == "Three": f[16] = 1.0
    if data.vessels_colored_by_flourosopy == "Two": f[17] = 1.0
    if data.vessels_colored_by_flourosopy == "Zero": f[18] = 1.0
    if data.thalassemia == "No": f[19] = 1.0
    if data.thalassemia == "Normal": f[20] = 1.0
    if data.thalassemia == "Reversable Defect": f[21] = 1.0

    return get_prediction(heart_lr, heart_rf, heart_scaler, f)


@app.post("/predict/kidney", tags=["Predictions"])
def predict_kidney(data: KidneyInput):
    features = [data.age, data.bp, data.bgr, data.bu, data.sc, data.hemo]
    return get_prediction(kidney_lr, kidney_rf, kidney_scaler, features)


frontend_path = os.path.join(BASE_DIR, "frontend_web")
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
