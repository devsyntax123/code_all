"""
routers/liver_disease.py  — Service #11
POST /liver-disease/predict
Input: 10 ILPD-pattern features
Output: liver disease risk + biomarker analysis
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import numpy as np
import joblib
from pathlib import Path
from utils.logger import logger, mark_loading, mark_ready, mark_failed, record_request

router = APIRouter(prefix="/liver-disease", tags=["11 · Liver Disease"])
SERVICE_KEY = "liver_disease"
_model = None

def load_model():
    global _model
    mark_loading(SERVICE_KEY)
    try:
        path = Path("models/liver.joblib")
        if not path.exists():
            raise FileNotFoundError("Model not found")
        _model = joblib.load(path)
        mark_ready(SERVICE_KEY, "XGBoost+SMOTE loaded — 10 ILPD features (class imbalance handled)")
    except Exception as e:
        mark_failed(SERVICE_KEY, str(e))
        raise

class LiverInput(BaseModel):
    age:              float = Field(..., ge=4, le=100)
    gender:           Literal["Male", "Female"]
    total_bilirubin:  float = Field(..., ge=0.1, le=80,   description="mg/dL")
    direct_bilirubin: float = Field(..., ge=0.0, le=30,   description="mg/dL")
    alkaline_phosphotase: float = Field(..., ge=30, le=2500, description="IU/L")
    alamine_aminotransferase: float = Field(..., ge=5, le=2000, description="IU/L (ALT)")
    aspartate_aminotransferase: float = Field(..., ge=5, le=4000, description="IU/L (AST)")
    total_proteins:   float = Field(..., ge=1.0, le=10.0, description="g/dL")
    albumin:          float = Field(..., ge=0.5, le=6.0,  description="g/dL")
    albumin_globulin_ratio: float = Field(..., ge=0.1, le=3.0)

class LiverResult(BaseModel):
    prediction:       str
    probability:      float
    risk_level:       str
    abnormal_markers: list
    recommendation:   str

# Normal reference ranges
NORMALS = {
    "total_bilirubin":  (0.1, 1.2),
    "direct_bilirubin": (0.0, 0.3),
    "alkaline_phosphotase": (44, 147),
    "alamine_aminotransferase": (7, 40),
    "aspartate_aminotransferase": (10, 40),
    "total_proteins":   (6.0, 8.3),
    "albumin":          (3.5, 5.0),
    "albumin_globulin_ratio": (1.0, 2.5),
}

@router.post("/predict", response_model=LiverResult)
def predict_liver(data: LiverInput):
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")
    try:
        gender_enc = 1 if data.gender == "Male" else 0
        X = np.array([[data.age, gender_enc, data.total_bilirubin,
                       data.direct_bilirubin, data.alkaline_phosphotase,
                       data.alamine_aminotransferase, data.aspartate_aminotransferase,
                       data.total_proteins, data.albumin, data.albumin_globulin_ratio]])

        pred = int(_model.predict(X)[0])
        prob = float(_model.predict_proba(X)[0][1])

        # Identify abnormal biomarkers
        vals = {
            "total_bilirubin": data.total_bilirubin,
            "direct_bilirubin": data.direct_bilirubin,
            "alkaline_phosphotase": data.alkaline_phosphotase,
            "alamine_aminotransferase": data.alamine_aminotransferase,
            "aspartate_aminotransferase": data.aspartate_aminotransferase,
            "total_proteins": data.total_proteins,
            "albumin": data.albumin,
            "albumin_globulin_ratio": data.albumin_globulin_ratio,
        }
        abnormal = []
        for marker, val in vals.items():
            lo, hi = NORMALS[marker]
            if not (lo <= val <= hi):
                direction = "HIGH" if val > hi else "LOW"
                abnormal.append(f"{marker.replace('_',' ').title()}: {val} ({direction}; normal {lo}–{hi})")

        risk = "Low" if prob < 0.3 else "Moderate" if prob < 0.6 else "High"
        rec = {
            "Low":     "No immediate concern. Follow up with routine LFT in 6 months.",
            "Moderate":"Consult gastroenterologist. Repeat LFT in 4–6 weeks.",
            "High":    "Urgent hepatology referral. Avoid alcohol, review medications."
        }[risk]

        record_request(SERVICE_KEY, success=True)
        logger.info(f"[liver_disease] → {risk} | prob={round(prob,3)} | abnormal={len(abnormal)}")
        return LiverResult(
            prediction="Liver Disease Present" if pred else "No Liver Disease",
            probability=round(prob, 3),
            risk_level=risk,
            abnormal_markers=abnormal if abnormal else ["All markers within normal range"],
            recommendation=rec
        )
    except Exception as e:
        record_request(SERVICE_KEY, success=False)
        logger.error(f"[liver_disease] error: {e}")
        raise HTTPException(500, str(e))

@router.get("/health")
def health():
    from utils.logger import get_service_status
    return get_service_status(SERVICE_KEY)
