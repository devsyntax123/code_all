"""
routers/parkinsons.py  — Service #15
POST /parkinsons/predict-features  (numeric voice features — direct)
POST /parkinsons/predict-audio     (upload .wav file — extracts features via librosa)

Oxford dataset: 22 biomedical voice measurements
"""
from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
import numpy as np
import joblib
import tempfile
import os
from pathlib import Path
from utils.logger import logger, mark_loading, mark_ready, mark_failed, record_request

router = APIRouter(prefix="/parkinsons", tags=["15 · Parkinson's Voice Detection"])
SERVICE_KEY = "parkinsons_voice"
_model = None
_librosa_available = False

def load_model():
    global _model, _librosa_available
    mark_loading(SERVICE_KEY)
    try:
        path = Path("models/parkinsons.joblib")
        if not path.exists():
            raise FileNotFoundError("Model not found")
        _model = joblib.load(path)

        # Check librosa
        try:
            import librosa
            _librosa_available = True
            logger.info("[parkinsons] librosa available — audio upload endpoint active")
        except ImportError:
            logger.warning("[parkinsons] librosa not available — audio endpoint disabled, use feature endpoint")

        mark_ready(SERVICE_KEY,
                   f"XGBoost loaded — 22 voice features | audio={'yes' if _librosa_available else 'no'}")
    except Exception as e:
        mark_failed(SERVICE_KEY, str(e))
        raise

class ParkinsonsFeatureInput(BaseModel):
    mdvp_fo:    float = Field(..., description="Average vocal fundamental frequency (Hz)")
    mdvp_fhi:   float = Field(..., description="Maximum vocal fundamental frequency (Hz)")
    mdvp_flo:   float = Field(..., description="Minimum vocal fundamental frequency (Hz)")
    mdvp_jitter_pct: float = Field(..., description="MDVP Jitter %")
    mdvp_jitter_abs: float = Field(..., description="MDVP Jitter (Abs)")
    mdvp_rap:   float
    mdvp_ppq:   float
    jitter_ddp: float
    mdvp_shimmer: float
    mdvp_shimmer_db: float
    shimmer_apq3: float
    shimmer_apq5: float
    mdvp_apq:   float
    shimmer_dda: float
    nhr:        float = Field(..., description="Noise-to-harmonics ratio")
    hnr:        float = Field(..., description="Harmonics-to-noise ratio")
    rpde:       float = Field(..., description="Recurrence period density entropy")
    dfa:        float = Field(..., description="Detrended fluctuation analysis")
    spread1:    float
    spread2:    float
    d2:         float
    ppe:        float = Field(..., description="Pitch period entropy")

class ParkinsonsResult(BaseModel):
    prediction:   str
    probability:  float
    risk_level:   str
    key_indicators: list
    recommendation: str

def _run_prediction(features_array: np.ndarray):
    pred = int(_model.predict(features_array)[0])
    prob = float(_model.predict_proba(features_array)[0][1])

    f = features_array[0]
    indicators = []
    if f[3] > 0.01:   indicators.append(f"Elevated jitter {round(f[3]*100,3)}% (normal <1%)")
    if f[8] > 0.04:   indicators.append(f"Elevated shimmer {round(f[8],4)} (normal <0.04)")
    if f[14] > 0.15:  indicators.append(f"High NHR {round(f[14],4)} (normal <0.15)")
    if f[15] < 20:    indicators.append(f"Low HNR {round(f[15],2)} (normal >20)")

    risk = "Low" if prob < 0.3 else "Moderate" if prob < 0.6 else "High"
    rec_map = {
        "Low":     "No significant Parkinson's indicators. Monitor voice changes annually.",
        "Moderate":"Consult a neurologist for further evaluation. Voice therapy may help.",
        "High":    "Strong Parkinson's indicators detected. Urgent neurology referral recommended."
    }
    return ParkinsonsResult(
        prediction="Parkinson's Likely" if pred else "No Parkinson's Detected",
        probability=round(prob, 3),
        risk_level=risk,
        key_indicators=indicators if indicators else ["No major acoustic anomalies"],
        recommendation=rec_map[risk]
    )

@router.post("/predict-features", response_model=ParkinsonsResult)
def predict_from_features(data: ParkinsonsFeatureInput):
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")
    try:
        X = np.array([[data.mdvp_fo, data.mdvp_fhi, data.mdvp_flo,
                       data.mdvp_jitter_pct, data.mdvp_jitter_abs,
                       data.mdvp_rap, data.mdvp_ppq, data.jitter_ddp,
                       data.mdvp_shimmer, data.mdvp_shimmer_db,
                       data.shimmer_apq3, data.shimmer_apq5, data.mdvp_apq,
                       data.shimmer_dda, data.nhr, data.hnr,
                       data.rpde, data.dfa, data.spread1, data.spread2,
                       data.d2, data.ppe]])
        result = _run_prediction(X)
        record_request(SERVICE_KEY, success=True)
        logger.info(f"[parkinsons] features → {result.risk_level} | prob={result.probability}")
        return result
    except Exception as e:
        record_request(SERVICE_KEY, success=False)
        logger.error(f"[parkinsons] error: {e}")
        raise HTTPException(500, str(e))

@router.post("/predict-audio", response_model=ParkinsonsResult)
async def predict_from_audio(file: UploadFile = File(...)):
    """Upload a .wav file — features extracted automatically via librosa."""
    if not _librosa_available:
        raise HTTPException(501, "librosa not installed. Use /predict-features with numeric values instead.")
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")
    try:
        import librosa
        contents = await file.read()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        y_audio, sr = librosa.load(tmp_path, sr=None, mono=True)
        os.unlink(tmp_path)

        # Extract voice features approximating Oxford dataset measurements
        fo  = float(np.mean(librosa.yin(y_audio, fmin=50, fmax=500, sr=sr)))
        fhi = float(np.max(librosa.yin(y_audio, fmin=50, fmax=500, sr=sr)))
        flo = float(np.min(librosa.yin(y_audio, fmin=50, fmax=500, sr=sr)))

        # Jitter approximation from fundamental frequency variation
        f0_series = librosa.yin(y_audio, fmin=50, fmax=500, sr=sr)
        f0_series = f0_series[f0_series > 50]
        jitter_pct = float(np.std(np.diff(f0_series)) / (np.mean(f0_series) + 1e-9))
        jitter_abs = jitter_pct / (fo + 1e-9)

        # Shimmer from amplitude variation
        rms = librosa.feature.rms(y=y_audio)[0]
        shimmer = float(np.std(rms) / (np.mean(rms) + 1e-9))

        # HNR approximation
        hnr_val = float(10 * np.log10((np.mean(rms**2) + 1e-9) / (np.var(y_audio) + 1e-9) + 1))

        # Use median values for features we can't easily extract
        X = np.array([[fo, fhi, flo,
                       min(jitter_pct, 0.1), min(jitter_abs, 0.001),
                       jitter_pct*0.5, jitter_pct*0.55, jitter_pct*1.5,
                       shimmer, shimmer*9, shimmer*0.5, shimmer*0.65, shimmer*1.1,
                       shimmer*1.5, 0.02, hnr_val,
                       0.48, 0.72, -5.0, 0.2, 2.3, 0.18]])

        result = _run_prediction(X)
        record_request(SERVICE_KEY, success=True)
        logger.info(f"[parkinsons] audio → {result.risk_level} | fo={round(fo,1)}Hz")
        return result
    except Exception as e:
        record_request(SERVICE_KEY, success=False)
        logger.error(f"[parkinsons] audio error: {e}")
        raise HTTPException(500, str(e))

@router.get("/health")
def health():
    from utils.logger import get_service_status
    return get_service_status(SERVICE_KEY)
