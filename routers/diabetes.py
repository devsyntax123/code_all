"""
routers/diabetes.py  — Service #2
POST /diabetes/predict
Input: 8 clinical features (Pima Indian dataset pattern)
Output: diabetic / not-diabetic + probability + risk level
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import joblib
from pathlib import Path
from utils.logger import logger, mark_loading, mark_ready, mark_failed, record_request

router = APIRouter(prefix="/diabetes", tags=["2 · Diabetes Prediction"])
SERVICE_KEY = "diabetes"
_model = None

def load_model():
    global _model
    mark_loading(SERVICE_KEY)
    try:
        path = Path("models/diabetes.joblib")
        if not path.exists():
            raise FileNotFoundError("Model not found")
        _model = joblib.load(path)
        mark_ready(SERVICE_KEY, "XGBoost loaded — 8 features (Pima pattern)")
    except Exception as e:
        mark_failed(SERVICE_KEY, str(e))
        raise

class DiabetesInput(BaseModel):
    pregnancies: float = Field(..., ge=0, le=17,   description="Number of pregnancies")
    glucose:     float = Field(..., ge=0, le=300,  description="Plasma glucose (mg/dL)")
    blood_pressure: float = Field(..., ge=0, le=200, description="Diastolic BP (mmHg)")
    skin_thickness: float = Field(..., ge=0, le=100, description="Triceps skin fold (mm)")
    insulin:     float = Field(..., ge=0, le=900,  description="2-Hour serum insulin (µU/ml)")
    bmi:         float = Field(..., ge=0, le=70,   description="Body mass index")
    diabetes_pedigree: float = Field(..., ge=0, le=3, description="Diabetes pedigree function")
    age:         float = Field(..., ge=1, le=120,  description="Age in years")

class DiabetesResult(BaseModel):
    prediction:   str
    probability:  float
    risk_level:   str
    interpretation: str

@router.post("/predict", response_model=DiabetesResult)
def predict_diabetes(data: DiabetesInput):
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")
    try:
        X = np.array([[data.pregnancies, data.glucose, data.blood_pressure,
                       data.skin_thickness, data.insulin, data.bmi,
                       data.diabetes_pedigree, data.age]])
        pred = int(_model.predict(X)[0])
        prob = float(_model.predict_proba(X)[0][1])

        if prob < 0.3:
            risk, interp = "Low", "Low risk of diabetes. Maintain healthy lifestyle."
        elif prob < 0.6:
            risk, interp = "Moderate", "Moderate risk. Lifestyle changes recommended. Follow up with doctor."
        else:
            risk, interp = "High", "High risk. Please consult a physician for diagnostic confirmation."

        record_request(SERVICE_KEY, success=True)
        logger.info(f"[diabetes] → {'Diabetic' if pred else 'Not Diabetic'} | prob={round(prob,3)}")
        return DiabetesResult(
            prediction="Diabetic" if pred else "Not Diabetic",
            probability=round(prob, 3),
            risk_level=risk,
            interpretation=interp
        )
    except Exception as e:
        record_request(SERVICE_KEY, success=False)
        logger.error(f"[diabetes] error: {e}")
        raise HTTPException(500, str(e))

@router.get("/health")
def health():
    from utils.logger import get_service_status
    return get_service_status(SERVICE_KEY)
