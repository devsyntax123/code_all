"""
routers/thyroid.py  — Service #16
POST /thyroid/predict
Input: TSH, T3, T4, T4U, FTI + age/sex/meds
Output: normal / hypothyroid / hyperthyroid + clinical interpretation
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import numpy as np
import joblib
from pathlib import Path
from utils.logger import logger, mark_loading, mark_ready, mark_failed, record_request

router = APIRouter(prefix="/thyroid", tags=["16 · Thyroid Disease Classifier"])
SERVICE_KEY = "thyroid"
_model = None

THYROID_MAP = {
    0: ("Normal",       "none",   "Thyroid function appears normal."),
    1: ("Hypothyroid",  "medium", "Low thyroid activity detected. Consult endocrinologist."),
    2: ("Hyperthyroid", "medium", "Overactive thyroid detected. Consult endocrinologist."),
}

# Normal lab ranges
RANGES = {
    "tsh":  (0.4, 4.0,  "mIU/L"),
    "t3":   (0.9, 2.8,  "nmol/L"),
    "t4":   (5.0, 12.0, "µg/dL"),
    "t4u":  (0.7, 1.3,  "ratio"),
    "fti":  (85,  185,  "index"),
}

def load_model():
    global _model
    mark_loading(SERVICE_KEY)
    try:
        path = Path("models/thyroid.joblib")
        if not path.exists():
            raise FileNotFoundError("Model not found")
        _model = joblib.load(path)
        mark_ready(SERVICE_KEY, "GradientBoosting loaded — 8 features (TSH/T3/T4 + demographics)")
    except Exception as e:
        mark_failed(SERVICE_KEY, str(e))
        raise

class ThyroidInput(BaseModel):
    tsh:     float = Field(..., ge=0.01, le=100, description="TSH level (mIU/L)")
    t3:      float = Field(..., ge=0.0,  le=20,  description="T3 level (nmol/L)")
    t4:      float = Field(..., ge=0.0,  le=30,  description="T4 level (µg/dL)")
    t4u:     float = Field(..., ge=0.1,  le=3.0, description="T4U (ratio)")
    fti:     float = Field(..., ge=1,    le=400,  description="Free Thyroxine Index")
    age:     float = Field(..., ge=1,    le=120)
    sex:     Literal["Male", "Female"]
    on_thyroxine: int = Field(0, ge=0, le=1, description="Currently on thyroxine medication")

class ThyroidResult(BaseModel):
    condition:        str
    severity:         str
    confidence:       float
    clinical_interpretation: str
    out_of_range_labs: list
    recommendation:   str

@router.post("/predict", response_model=ThyroidResult)
def predict_thyroid(data: ThyroidInput):
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")
    try:
        sex_enc = 1 if data.sex == "Male" else 0
        X = np.array([[data.tsh, data.t3, data.t4, data.t4u, data.fti,
                       data.age, sex_enc, data.on_thyroxine]])
        pred  = int(_model.predict(X)[0])
        proba = _model.predict_proba(X)[0]
        conf  = round(float(proba[pred]), 3)

        # Hard override from TSH (gold standard marker)
        if data.tsh > 5.5:
            pred = 1
        elif data.tsh < 0.3:
            pred = 2

        cond, severity, interp = THYROID_MAP[pred]

        # Detailed interpretation
        details = {
            0: "TSH, T3, T4 values are within normal range. No thyroid dysfunction detected.",
            1: (f"TSH={data.tsh} (elevated, normal 0.4–4.0). Low T4 activity suggests the thyroid "
                f"is underactive. Symptoms may include fatigue, weight gain, cold sensitivity."),
            2: (f"TSH={data.tsh} (suppressed, normal 0.4–4.0). Elevated T3/T4 suggests the thyroid "
                f"is overactive. Symptoms may include weight loss, heart palpitations, anxiety."),
        }

        # Flag abnormal labs
        lab_vals = {"tsh": data.tsh, "t3": data.t3, "t4": data.t4,
                    "t4u": data.t4u, "fti": data.fti}
        out_of_range = []
        for lab, val in lab_vals.items():
            lo, hi, unit = RANGES[lab]
            if not (lo <= val <= hi):
                tag = "HIGH" if val > hi else "LOW"
                out_of_range.append(f"{lab.upper()}: {val} {unit} ({tag}; normal {lo}–{hi})")

        rec_map = {
            0: "No treatment needed. Annual thyroid check if over 40.",
            1: "Levothyroxine therapy may be prescribed. Endocrinology referral.",
            2: "Antithyroid medications or RAI therapy may be needed. Specialist consult.",
        }
        record_request(SERVICE_KEY, success=True)
        logger.info(f"[thyroid] → {cond} | TSH={data.tsh} | conf={conf}")
        return ThyroidResult(
            condition=cond,
            severity=severity,
            confidence=conf,
            clinical_interpretation=details[pred],
            out_of_range_labs=out_of_range if out_of_range else ["All thyroid labs within normal range"],
            recommendation=rec_map[pred]
        )
    except Exception as e:
        record_request(SERVICE_KEY, success=False)
        logger.error(f"[thyroid] error: {e}")
        raise HTTPException(500, str(e))

@router.get("/health")
def health():
    from utils.logger import get_service_status
    return get_service_status(SERVICE_KEY)
