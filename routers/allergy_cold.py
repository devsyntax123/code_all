"""
routers/allergy_cold.py  — Service #13
POST /allergy-cold/predict
Input: 8 symptom flags + duration
Output: condition (cold/flu/allergy/sinusitis) + confidence + treatment
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import joblib
from pathlib import Path
from utils.logger import logger, mark_loading, mark_ready, mark_failed, record_request

router = APIRouter(prefix="/allergy-cold", tags=["13 · Allergy / Cold Checker"])
SERVICE_KEY = "allergy_cold"
_model = None

CONDITION_MAP = {
    0: ("Common Cold",   "low",    "Rest, fluids, OTC decongestants. Usually resolves in 7–10 days."),
    1: ("Influenza",     "medium", "Rest, antivirals within 48h if possible. Monitor for complications."),
    2: ("Allergic Rhinitis", "low","Antihistamines, nasal steroids. Identify and avoid allergens."),
    3: ("Sinusitis",     "medium", "Saline irrigation, decongestants. Antibiotics if bacterial (see GP)."),
}

def load_model():
    global _model
    mark_loading(SERVICE_KEY)
    try:
        path = Path("models/allergy_cold.joblib")
        if not path.exists():
            raise FileNotFoundError("Model not found")
        _model = joblib.load(path)
        mark_ready(SERVICE_KEY, "RandomForest loaded — 8 symptom flags")
    except Exception as e:
        mark_failed(SERVICE_KEY, str(e))
        raise

class AllergyInput(BaseModel):
    runny_nose:     int = Field(..., ge=0, le=1)
    sneezing:       int = Field(..., ge=0, le=1)
    sore_throat:    int = Field(..., ge=0, le=1)
    body_ache:      int = Field(..., ge=0, le=1)
    itchy_eyes:     int = Field(..., ge=0, le=1)
    fever:          int = Field(..., ge=0, le=1)
    nasal_congestion: int = Field(..., ge=0, le=1)
    fatigue:        int = Field(..., ge=0, le=1)
    duration_days:  int = Field(1, ge=1, le=90, description="How many days symptoms have lasted")

class AllergyResult(BaseModel):
    condition:       str
    severity:        str
    confidence:      float
    treatment:       str
    see_doctor_if:   list

@router.post("/predict", response_model=AllergyResult)
def predict_allergy(data: AllergyInput):
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")
    try:
        X = np.array([[data.runny_nose, data.sneezing, data.sore_throat,
                       data.body_ache, data.itchy_eyes, data.fever,
                       data.nasal_congestion, data.fatigue]])
        pred  = int(_model.predict(X)[0])
        proba = _model.predict_proba(X)[0]

        # Duration-based overrides
        if data.duration_days > 14 and pred == 0:
            pred = 3  # likely sinusitis if cold lasts too long
        if data.itchy_eyes and not data.fever and data.duration_days > 7:
            pred = 2  # persistent itchy eyes without fever → allergy

        name, severity, treatment = CONDITION_MAP[pred]
        conf = round(float(proba[pred]), 3)

        see_doctor = []
        if data.fever:                  see_doctor.append("Fever persists beyond 3 days")
        if data.duration_days > 10:     see_doctor.append("Symptoms lasting more than 10 days")
        if data.body_ache and data.fever: see_doctor.append("High fever with body aches (rule out flu)")

        record_request(SERVICE_KEY, success=True)
        logger.info(f"[allergy_cold] → {name} | conf={conf}")
        return AllergyResult(
            condition=name,
            severity=severity,
            confidence=conf,
            treatment=treatment,
            see_doctor_if=see_doctor if see_doctor else ["No immediate red flags"]
        )
    except Exception as e:
        record_request(SERVICE_KEY, success=False)
        logger.error(f"[allergy_cold] error: {e}")
        raise HTTPException(500, str(e))

@router.get("/health")
def health():
    from utils.logger import get_service_status
    return get_service_status(SERVICE_KEY)
