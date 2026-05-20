from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os
from typing import List

app = FastAPI(title="Health Prediction API", description="API for Diabetes, Heart, and Kidney Disease Prediction")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Relative paths since we will run from the root project folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load models safely
def load_pkl(filename):
    path = os.path.join(BASE_DIR, filename)
    if os.path.exists(path):
        return joblib.load(path)
    print(f"Warning: {filename} not found.")
    return None

diabetes_lr = load_pkl("diabetes_model.pkl")
diabetes_rf = load_pkl("diabetes_rf_model.pkl")
diabetes_scaler = load_pkl("diabetes_scaler.pkl")

heart_lr = load_pkl("heart_model.pkl")
heart_rf = load_pkl("heart_rf_model.pkl")
heart_scaler = load_pkl("heart_scaler.pkl")

kidney_lr = load_pkl("kidney_model.pkl")
kidney_rf = load_pkl("kidney_rf_model.pkl")
kidney_scaler = load_pkl("kidney_scaler.pkl")


class DiabetesInput(BaseModel):
    """Input model for diabetes prediction with clinically valid field ranges."""
    glucose: float = Field(..., ge=0, le=500,
        description="Plasma glucose concentration (mg/dL). Range: 0–500.")
    bmi: float = Field(..., ge=0, le=100,
        description="Body Mass Index (kg/m²). Range: 0–100.")
    age: float = Field(..., ge=1, le=120,
        description="Age in years. Range: 1–120.")
    insulin: float = Field(..., ge=0, le=900,
        description="2-Hour serum insulin (μU/mL). Range: 0–900.")


class HeartInput(BaseModel):
    """Input model for heart disease prediction with clinically valid field ranges."""
    age: float = Field(..., ge=1, le=120,
        description="Age in years. Range: 1–120.")
    resting_blood_pressure: float = Field(..., ge=50, le=250,
        description="Resting blood pressure (mm Hg). Range: 50–250.")
    cholestoral: float = Field(..., ge=100, le=600,
        description="Serum cholesterol (mg/dl). Range: 100–600.")
    max_heart_rate: float = Field(..., ge=60, le=220,
        description="Maximum heart rate achieved (bpm). Range: 60–220.")
    oldpeak: float = Field(..., ge=0, le=10,
        description="ST depression induced by exercise relative to rest. Range: 0–10.")
    sex: str = Field(..., description="Patient sex: 'Male' or 'Female'.")
    chest_pain_type: str = Field(...,
        description="Chest pain type: 'Typical angina', 'Atypical angina', 'Non-anginal pain', or 'Asymptomatic'.")
    fasting_blood_sugar: str = Field(...,
        description="Fasting blood sugar category: 'Lower than 120 mg/ml' or 'Greater than 120 mg/ml'.")
    rest_ecg: str = Field(...,
        description="Resting ECG results: 'Normal', 'ST-T wave abnormality', or 'Left ventricular hypertrophy'.")
    exercise_induced_angina: str = Field(...,
        description="Exercise induced angina: 'Yes' or 'No'.")
    slope: str = Field(...,
        description="Slope of the peak exercise ST segment: 'Upsloping', 'Flat', or 'Downsloping'.")
    vessels_colored_by_flourosopy: str = Field(...,
        description="Number of major vessels colored by fluoroscopy: 'Zero', 'One', 'Two', or 'Three'.")
    thalassemia: str = Field(...,
        description="Thalassemia type: 'No', 'Normal', 'Fixed Defect', or 'Reversable Defect'.")


class KidneyInput(BaseModel):
    """Input model for kidney disease prediction with clinically valid field ranges."""
    age: float = Field(..., ge=1, le=120,
        description="Age in years. Range: 1–120.")
    bp: float = Field(..., ge=50, le=180,
        description="Blood pressure (mm/Hg). Range: 50–180.")
    bgr: float = Field(..., ge=50, le=500,
        description="Blood glucose random (mg/dl). Range: 50–500.")
    bu: float = Field(..., ge=0, le=400,
        description="Blood urea (mg/dl). Range: 0–400.")
    sc: float = Field(..., ge=0.0, le=50.0,
        description="Serum creatinine (mg/dl). Range: 0.0–50.0.")
    hemo: float = Field(..., ge=3.0, le=25.0,
        description="Hemoglobin (g/dl). Range: 3.0–25.0.")


def get_prediction(lr_model, rf_model, scaler, feature_array):
    if lr_model is None or rf_model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Models not loaded properly.")
    
    scaled_features = scaler.transform([feature_array])
    
    # get probabilities (assuming binary classification where index 1 is positive class)
    lr_prob = float(lr_model.predict_proba(scaled_features)[0][1])
    rf_prob = float(rf_model.predict_proba(scaled_features)[0][1])
    
    # ensemble is simple average
    ensemble_prob = (lr_prob + rf_prob) / 2
    prediction = int(ensemble_prob > 0.5)
    
    return {
        "prediction": prediction,
        "ensemble_probability": ensemble_prob,
        "lr_probability": lr_prob,
        "rf_probability": rf_prob
    }


@app.post("/predict/diabetes")
def predict_diabetes(data: DiabetesInput):
    features = [data.glucose, data.bmi, data.age, data.insulin]
    return get_prediction(diabetes_lr, diabetes_rf, diabetes_scaler, features)

@app.post("/predict/heart")
def predict_heart(data: HeartInput):
    # Mapping to 22 features
    # features: ['age', 'resting_blood_pressure', 'cholestoral', 'max_heart_rate', 'oldpeak', 
    # 'sex_Male', 'chest_pain_type_Atypical angina', 'chest_pain_type_Non-anginal pain', 
    # 'chest_pain_type_Typical angina', 'fasting_blood_sugar_Lower than 120 mg/ml', 
    # 'rest_ecg_Normal', 'rest_ecg_ST-T wave abnormality', 'exercise_induced_angina_Yes', 
    # 'slope_Flat', 'slope_Upsloping', 'vessels_colored_by_flourosopy_One', 
    # 'vessels_colored_by_flourosopy_Three', 'vessels_colored_by_flourosopy_Two', 
    # 'vessels_colored_by_flourosopy_Zero', 'thalassemia_No', 'thalassemia_Normal', 'thalassemia_Reversable Defect']
    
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


@app.post("/predict/kidney")
def predict_kidney(data: KidneyInput):
    features = [data.age, data.bp, data.bgr, data.bu, data.sc, data.hemo]
    return get_prediction(kidney_lr, kidney_rf, kidney_scaler, features)

frontend_path = os.path.join(BASE_DIR, "frontend_web")
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
