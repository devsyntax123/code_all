"""
routers/covid_triage.py  — Service #9
POST /covid-triage/predict
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import joblib
from pathlib import Path
from utils.logger import logger, mark_loading, mark_ready, mark_failed, record_request

router = APIRouter(prefix="/covid-triage", tags=["9 · COVID-19 Symptom Triage"])
SERVICE_KEY = "covid_triage"
_model = None

RISK_MAP = {0: "Low", 1: "Medium", 2: "High"}
ACTIONS = {
    "Low":    "Self-monitor at home. Rest, hydrate. Isolate if symptomatic.",
    "Medium": "Get tested immediately. Isolate. Contact your GP.",
    "High":   "Seek urgent medical care. Call emergency services if SpO2 < 90%."
}

def load_model():
    global _model
    mark_loading(SERVICE_KEY)
    try:
        path = Path("models/covid.joblib")
        if not path.exists():
            raise FileNotFoundError("Model not found")
        _model = joblib.load(path)
        mark_ready(SERVICE_KEY, "RandomForest loaded — 7 features COVID triage")
    except Exception as e:
        mark_failed(SERVICE_KEY, str(e))
        raise

class CovidInput(BaseModel):
    temperature:       float = Field(..., ge=35.0, le=43.0, description="Body temp °C")
    cough:             int   = Field(..., ge=0, le=1)
    loss_of_taste_smell: int = Field(..., ge=0, le=1)
    shortness_of_breath: int = Field(..., ge=0, le=1)
    spo2:              float = Field(..., ge=70.0, le=100.0, description="Oxygen saturation %")
    age:               float = Field(..., ge=1, le=120)
    known_contact:     int   = Field(..., ge=0, le=1, description="Known COVID exposure")

class CovidResult(BaseModel):
    risk_level:       str
    risk_score:       float
    action_required:  str
    critical_flags:   list

@router.post("/predict", response_model=CovidResult)
def predict_covid(data: CovidInput):
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")
    try:
        X = np.array([[data.temperature, data.cough, data.loss_of_taste_smell,
                       data.shortness_of_breath, data.spo2, data.age, data.known_contact]])
        pred  = int(_model.predict(X)[0])
        proba = _model.predict_proba(X)[0]

        # Override with hard rules for safety-critical values
        if data.spo2 < 90:    pred = 2
        if data.temperature > 40.0 and data.shortness_of_breath: pred = 2

        flags = []
        if data.spo2 < 90:          flags.append(f"⚠ CRITICAL: SpO2 {data.spo2}% — oxygen dangerously low")
        elif data.spo2 < 94:        flags.append(f"SpO2 {data.spo2}% — borderline, monitor closely")
        if data.temperature > 39.5: flags.append(f"High fever {data.temperature}°C")
        if data.shortness_of_breath: flags.append("Shortness of breath — seek medical attention")

        risk = RISK_MAP[pred]
        score = float(proba[pred])
        record_request(SERVICE_KEY, success=True)
        logger.info(f"[covid_triage] → {risk} | spo2={data.spo2} | temp={data.temperature}")
        return CovidResult(
            risk_level=risk,
            risk_score=round(score, 3),
            action_required=ACTIONS[risk],
            critical_flags=flags
        )
    except Exception as e:
        record_request(SERVICE_KEY, success=False)
        logger.error(f"[covid_triage] error: {e}")
        raise HTTPException(500, str(e))

@router.get("/health")
def health():
    from utils.logger import get_service_status
    return get_service_status(SERVICE_KEY)
