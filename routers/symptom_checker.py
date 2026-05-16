"""
routers/symptom_checker.py  — Service #1
POST /symptom-checker/predict
Input: 20 binary symptom flags
Output: predicted disease + confidence + severity
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import joblib
from pathlib import Path
from utils.logger import logger, mark_loading, mark_ready, mark_failed, record_request

router = APIRouter(prefix="/symptom-checker", tags=["1 · Symptom Checker"])

SERVICE_KEY = "symptom_checker"
DISEASE_MAP = {
    0: ("Common Cold",     "low",    "Rest, fluids, OTC medication"),
    1: ("Influenza",       "medium", "Rest, antivirals if early, monitor temperature"),
    2: ("Migraine",        "low",    "Pain relievers, rest in dark room"),
    3: ("Gastritis",       "low",    "Antacids, bland diet, avoid spicy food"),
    4: ("Diabetes",        "high",   "Consult doctor immediately for blood glucose test"),
    5: ("Hypertension",    "high",   "Reduce sodium, exercise, consult cardiologist"),
    6: ("Anemia",          "medium", "Iron-rich diet, supplements, doctor consult"),
    7: ("Asthma",          "medium", "Bronchodilators, avoid triggers, specialist consult"),
    8: ("Typhoid",         "high",   "Antibiotics required — see doctor immediately"),
}

_model = None

def load_model():
    global _model
    mark_loading(SERVICE_KEY)
    try:
        path = Path("models/symptom_checker.joblib")
        if not path.exists():
            raise FileNotFoundError("Model not found. Run model_trainer first.")
        _model = joblib.load(path)
        mark_ready(SERVICE_KEY, "RandomForest loaded — 20 symptoms → 9 diseases")
    except Exception as e:
        mark_failed(SERVICE_KEY, str(e))
        raise

class SymptomInput(BaseModel):
    fever:           int = Field(0, ge=0, le=1, description="1=yes, 0=no")
    cough:           int = Field(0, ge=0, le=1)
    headache:        int = Field(0, ge=0, le=1)
    fatigue:         int = Field(0, ge=0, le=1)
    nausea:          int = Field(0, ge=0, le=1)
    vomiting:        int = Field(0, ge=0, le=1)
    diarrhea:        int = Field(0, ge=0, le=1)
    chest_pain:      int = Field(0, ge=0, le=1)
    shortness_breath:int = Field(0, ge=0, le=1)
    sore_throat:     int = Field(0, ge=0, le=1)
    runny_nose:      int = Field(0, ge=0, le=1)
    body_ache:       int = Field(0, ge=0, le=1)
    chills:          int = Field(0, ge=0, le=1)
    sweating:        int = Field(0, ge=0, le=1)
    loss_appetite:   int = Field(0, ge=0, le=1)
    joint_pain:      int = Field(0, ge=0, le=1)
    abdominal_pain:  int = Field(0, ge=0, le=1)
    itching:         int = Field(0, ge=0, le=1)
    yellowish_skin:  int = Field(0, ge=0, le=1)
    dark_urine:      int = Field(0, ge=0, le=1)

class SymptomResult(BaseModel):
    predicted_disease: str
    severity:          str
    confidence:        float
    recommendation:    str
    top_3:             list

@router.post("/predict", response_model=SymptomResult)
def predict_symptom(data: SymptomInput):
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")
    try:
        features = np.array([[
            data.fever, data.cough, data.headache, data.fatigue,
            data.nausea, data.vomiting, data.diarrhea, data.chest_pain,
            data.shortness_breath, data.sore_throat, data.runny_nose,
            data.body_ache, data.chills, data.sweating, data.loss_appetite,
            data.joint_pain, data.abdominal_pain, data.itching,
            data.yellowish_skin, data.dark_urine
        ]])
        pred = int(_model.predict(features)[0])
        proba = _model.predict_proba(features)[0]
        top3_idx = proba.argsort()[-3:][::-1]
        top3 = [{"disease": DISEASE_MAP[i][0], "confidence": round(float(proba[i]), 3)}
                for i in top3_idx if i in DISEASE_MAP]
        disease, severity, rec = DISEASE_MAP.get(pred, ("Unknown", "unknown", "Consult a doctor"))
        record_request(SERVICE_KEY, success=True)
        logger.info(f"[symptom_checker] → {disease} ({round(float(proba[pred]),3)})")
        return SymptomResult(
            predicted_disease=disease,
            severity=severity,
            confidence=round(float(proba[pred]), 3),
            recommendation=rec,
            top_3=top3
        )
    except Exception as e:
        record_request(SERVICE_KEY, success=False)
        logger.error(f"[symptom_checker] error: {e}")
        raise HTTPException(500, str(e))

@router.get("/health")
def health():
    from utils.logger import get_service_status
    return get_service_status(SERVICE_KEY)
