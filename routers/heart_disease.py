"""
routers/heart_disease.py  — Service #3
POST /heart-disease/predict
Input: 13 Cleveland dataset features
Output: risk probability + category + detailed interpretation
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import joblib
from pathlib import Path
from utils.logger import logger, mark_loading, mark_ready, mark_failed, record_request

router = APIRouter(prefix="/heart-disease", tags=["3 · Heart Disease Risk"])
SERVICE_KEY = "heart_disease"
_model = None

CHEST_PAIN_TYPES = {0: "Typical Angina", 1: "Atypical Angina",
                    2: "Non-Anginal Pain", 3: "Asymptomatic"}
THAL_TYPES = {0: "Normal", 1: "Fixed Defect", 2: "Reversible Defect", 3: "Unknown"}

def load_model():
    global _model
    mark_loading(SERVICE_KEY)
    try:
        path = Path("models/heart_disease.joblib")
        if not path.exists():
            raise FileNotFoundError("Model not found")
        _model = joblib.load(path)
        mark_ready(SERVICE_KEY, "GradientBoosting loaded — 13 Cleveland features")
    except Exception as e:
        mark_failed(SERVICE_KEY, str(e))
        raise

class HeartInput(BaseModel):
    age:         float = Field(..., ge=1, le=120)
    sex:         int   = Field(..., ge=0, le=1,  description="1=Male, 0=Female")
    chest_pain:  int   = Field(..., ge=0, le=3,  description="0=typical angina … 3=asymptomatic")
    resting_bp:  float = Field(..., ge=80, le=250, description="Resting blood pressure (mmHg)")
    cholesterol: float = Field(..., ge=100, le=600, description="Serum cholesterol (mg/dl)")
    fasting_bs:  int   = Field(..., ge=0, le=1,  description="Fasting blood sugar >120mg/dl (1=true)")
    rest_ecg:    int   = Field(..., ge=0, le=2,  description="0=normal, 1=ST-T abnormality, 2=LV hypertrophy")
    max_hr:      float = Field(..., ge=60, le=250, description="Maximum heart rate achieved")
    exercise_angina: int = Field(..., ge=0, le=1, description="Exercise-induced angina (1=yes)")
    oldpeak:     float = Field(..., ge=0, le=8,  description="ST depression (exercise vs rest)")
    slope:       int   = Field(..., ge=0, le=2,  description="Slope of peak exercise ST (0=up,1=flat,2=down)")
    ca:          int   = Field(..., ge=0, le=3,  description="Major vessels coloured by fluoroscopy (0-3)")
    thal:        int   = Field(..., ge=0, le=3,  description="Thalassemia (0=normal, 1=fixed, 2=reversible)")

class HeartResult(BaseModel):
    prediction:     str
    probability:    float
    risk_category:  str
    key_risk_factors: list
    recommendation: str

@router.post("/predict", response_model=HeartResult)
def predict_heart(data: HeartInput):
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")
    try:
        X = np.array([[data.age, data.sex, data.chest_pain, data.resting_bp,
                       data.cholesterol, data.fasting_bs, data.rest_ecg,
                       data.max_hr, data.exercise_angina, data.oldpeak,
                       data.slope, data.ca, data.thal]])
        pred = int(_model.predict(X)[0])
        prob = float(_model.predict_proba(X)[0][1])

        # Identify key risk factors
        risks = []
        if data.age > 55: risks.append("Age > 55")
        if data.cholesterol > 240: risks.append(f"High cholesterol ({data.cholesterol}mg/dl)")
        if data.resting_bp > 140: risks.append(f"High blood pressure ({data.resting_bp}mmHg)")
        if data.exercise_angina: risks.append("Exercise-induced angina")
        if data.ca > 0: risks.append(f"{data.ca} major vessels affected")
        if data.oldpeak > 2: risks.append(f"ST depression {data.oldpeak}")

        cat = "Low Risk" if prob < 0.3 else "Moderate Risk" if prob < 0.6 else "High Risk"
        rec_map = {
            "Low Risk": "Regular check-ups, healthy lifestyle.",
            "Moderate Risk": "Lifestyle modification + cardiology follow-up recommended.",
            "High Risk": "Immediate cardiology consultation required. Do not delay."
        }
        record_request(SERVICE_KEY, success=True)
        logger.info(f"[heart_disease] → {cat} | prob={round(prob,3)}")
        return HeartResult(
            prediction="Heart Disease Present" if pred else "No Heart Disease",
            probability=round(prob, 3),
            risk_category=cat,
            key_risk_factors=risks if risks else ["No major risk factors identified"],
            recommendation=rec_map[cat]
        )
    except Exception as e:
        record_request(SERVICE_KEY, success=False)
        logger.error(f"[heart_disease] error: {e}")
        raise HTTPException(500, str(e))

@router.get("/health")
def health():
    from utils.logger import get_service_status
    return get_service_status(SERVICE_KEY)
