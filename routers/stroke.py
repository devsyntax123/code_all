"""
routers/stroke.py  — Service #6
POST /stroke/predict
Input: 10 features (Kaggle stroke dataset pattern)
Output: stroke probability + risk level + FAST checklist
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import numpy as np
import joblib
from pathlib import Path
from utils.logger import logger, mark_loading, mark_ready, mark_failed, record_request

router = APIRouter(prefix="/stroke", tags=["6 · Stroke Risk"])
SERVICE_KEY = "stroke_risk"
_model = None

def load_model():
    global _model
    mark_loading(SERVICE_KEY)
    try:
        path = Path("models/stroke.joblib")
        if not path.exists():
            raise FileNotFoundError("Model not found")
        _model = joblib.load(path)
        mark_ready(SERVICE_KEY, "XGBoost loaded — 10 features (Kaggle stroke pattern)")
    except Exception as e:
        mark_failed(SERVICE_KEY, str(e))
        raise

WORK_TYPE = {"children": 0, "govt_job": 1, "never_worked": 2, "private": 3, "self_employed": 4}
SMOKING   = {"formerly_smoked": 0, "never_smoked": 1, "smokes": 2, "unknown": 3}

class StrokeInput(BaseModel):
    gender:          Literal["Male","Female","Other"]
    age:             float = Field(..., ge=0, le=120)
    hypertension:    int   = Field(..., ge=0, le=1, description="1=yes")
    heart_disease:   int   = Field(..., ge=0, le=1, description="1=yes")
    ever_married:    Literal["Yes","No"]
    work_type:       Literal["children","govt_job","never_worked","private","self_employed"]
    residence_type:  Literal["Urban","Rural"]
    avg_glucose_level: float = Field(..., ge=50, le=300, description="Average glucose (mg/dL)")
    bmi:             float = Field(..., ge=10, le=80)
    smoking_status:  Literal["formerly_smoked","never_smoked","smokes","unknown"]

class StrokeResult(BaseModel):
    stroke_probability: float
    risk_level:         str
    warning_signs:      list
    recommendation:     str

@router.post("/predict", response_model=StrokeResult)
def predict_stroke(data: StrokeInput):
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")
    try:
        gender_enc   = 0 if data.gender == "Female" else 1
        married_enc  = 1 if data.ever_married == "Yes" else 0
        work_enc     = WORK_TYPE[data.work_type]
        residence_enc= 0 if data.residence_type == "Rural" else 1
        smoking_enc  = SMOKING[data.smoking_status]

        X = np.array([[gender_enc, data.age, data.hypertension, data.heart_disease,
                       married_enc, work_enc, residence_enc,
                       data.avg_glucose_level, data.bmi, smoking_enc]])
        prob = float(_model.predict_proba(X)[0][1])

        warnings = []
        if data.hypertension:      warnings.append("Hypertension — major stroke risk factor")
        if data.heart_disease:     warnings.append("Existing heart disease increases risk")
        if data.avg_glucose_level > 140: warnings.append(f"High glucose ({data.avg_glucose_level}) — possible diabetes")
        if data.bmi > 30:          warnings.append(f"Obesity (BMI {data.bmi})")
        if data.smoking_status == "smokes": warnings.append("Active smoking — significant risk factor")
        if data.age > 65:          warnings.append("Age > 65 — elevated baseline risk")

        if prob < 0.1:   risk, rec = "Low",      "Maintain healthy lifestyle. Annual check-up."
        elif prob < 0.3: risk, rec = "Moderate",  "Address modifiable risks. Consult GP."
        elif prob < 0.6: risk, rec = "High",      "Urgent neurology/cardiology consultation needed."
        else:            risk, rec = "Very High", "URGENT: Seek immediate medical attention."

        record_request(SERVICE_KEY, success=True)
        logger.info(f"[stroke] → {risk} | prob={round(prob,3)}")
        return StrokeResult(
            stroke_probability=round(prob, 3),
            risk_level=risk,
            warning_signs=warnings if warnings else ["No major warning signs"],
            recommendation=rec
        )
    except Exception as e:
        record_request(SERVICE_KEY, success=False)
        logger.error(f"[stroke] error: {e}")
        raise HTTPException(500, str(e))

@router.get("/health")
def health():
    from utils.logger import get_service_status
    return get_service_status(SERVICE_KEY)
