"""
routers/mental_health.py  — Service #7
POST /mental-health/analyze
Input: free-text patient statement
Output: mental health classification + severity + recommendations

Uses HuggingFace DistilRoBERTa if available, falls back to keyword-based scoring.
AMD MI300X: torch will use ROCm automatically if installed.
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from utils.logger import logger, mark_loading, mark_ready, mark_failed, record_request

router = APIRouter(prefix="/mental-health", tags=["7 · Mental Health Sentiment"])
SERVICE_KEY = "mental_health"
_pipeline = None
_mode = "keyword"  # 'transformer' or 'keyword'

# Keyword patterns for fallback (and when transformer is too heavy to load at start)
KEYWORD_PATTERNS = {
    "depression": {
        "keywords": ["hopeless", "worthless", "empty", "numb", "crying", "sad",
                     "lonely", "depressed", "cannot sleep", "no energy", "no motivation",
                     "pointless", "useless", "give up", "nothing matters"],
        "severity_boost": ["suicidal", "end my life", "kill myself", "no reason to live"]
    },
    "anxiety": {
        "keywords": ["anxious", "worried", "panic", "nervous", "overthinking", "scared",
                     "fear", "stress", "restless", "heart racing", "sweating", "dread",
                     "cant breathe", "spiral"],
        "severity_boost": ["constant panic", "cant function", "paralyzed by fear"]
    },
    "ptsd": {
        "keywords": ["trauma", "flashback", "nightmare", "triggered", "avoid",
                     "hypervigilant", "numb", "re-experiencing", "intrusive"],
        "severity_boost": ["reliving", "cant escape", "always on edge"]
    },
    "bipolar": {
        "keywords": ["mood swings", "manic", "euphoric", "racing thoughts",
                     "impulsive", "grandiose", "no sleep needed", "spending spree"],
        "severity_boost": []
    },
    "normal": {
        "keywords": ["fine", "okay", "good", "happy", "doing well", "positive",
                     "motivated", "energetic", "grateful"],
        "severity_boost": []
    }
}

def _keyword_classify(text: str):
    text_lower = text.lower()
    scores = {}
    for label, data in KEYWORD_PATTERNS.items():
        score = sum(1 for kw in data["keywords"] if kw in text_lower)
        boost = sum(3 for kw in data["severity_boost"] if kw in text_lower)
        scores[label] = score + boost

    best = max(scores, key=scores.get)
    total = sum(scores.values()) or 1
    confidence = round(min(scores[best] / total, 0.95), 3)

    if scores[best] == 0:
        best, confidence = "normal", 0.6

    # severity
    if best == "normal":
        severity = "none"
    elif confidence < 0.4:
        severity = "mild"
    elif confidence < 0.7:
        severity = "moderate"
    else:
        severity = "severe"

    return best, confidence, severity

def load_model():
    global _pipeline, _mode
    mark_loading(SERVICE_KEY)
    try:
        from transformers import pipeline as hf_pipeline
        import torch
        logger.info("[mental_health] Attempting to load DistilRoBERTa...")
        _pipeline = hf_pipeline(
            "text-classification",
            model="mrm8488/distilroberta-finetuned-depression",
            device=0 if torch.cuda.is_available() else -1,
            top_k=None,
        )
        _mode = "transformer"
        mark_ready(SERVICE_KEY, "DistilRoBERTa loaded (transformer mode)")
    except Exception as e:
        logger.warning(f"[mental_health] Transformer unavailable ({e}), using keyword fallback")
        _mode = "keyword"
        mark_ready(SERVICE_KEY, "Keyword-based NLP mode (transformer not available)")

class MentalHealthInput(BaseModel):
    text: str = Field(..., min_length=5, max_length=2000,
                      description="Patient's free-text statement or journal entry")
    patient_age: int = Field(None, ge=5, le=120)

RECOMMENDATIONS = {
    "depression": {
        "mild":     "Consider speaking with a counselor. Practice self-care and maintain routine.",
        "moderate": "Professional therapy (CBT) recommended. Discuss with a psychiatrist.",
        "severe":   "Urgent: Please contact a mental health professional or crisis helpline immediately."
    },
    "anxiety": {
        "mild":     "Try breathing exercises and mindfulness. Reduce caffeine intake.",
        "moderate": "CBT or therapy recommended. Consider anxiety management program.",
        "severe":   "Please seek immediate support from a mental health professional."
    },
    "ptsd": {
        "mild":     "EMDR or trauma-focused therapy may help. Consider counseling.",
        "moderate": "Trauma-focused CBT recommended. Consult a PTSD specialist.",
        "severe":   "Urgent specialist referral needed. PTSD Crisis support available."
    },
    "bipolar": {
        "mild":     "Mood tracking recommended. Consult psychiatrist for evaluation.",
        "moderate": "Psychiatric evaluation recommended. Mood stabilizers may be discussed.",
        "severe":   "Urgent psychiatric consultation needed."
    },
    "normal": {
        "none":     "No significant mental health concerns detected. Maintain wellbeing practices.",
        "mild":     "Continue monitoring. Practice self-care.",
        "moderate": "Consider speaking to someone you trust.",
        "severe":   "Please consult a professional."
    }
}

class MentalHealthResult(BaseModel):
    classification:  str
    severity:        str
    confidence:      float
    recommendation:  str
    mode_used:       str
    disclaimer:      str

@router.post("/analyze", response_model=MentalHealthResult)
def analyze_mental_health(data: MentalHealthInput):
    try:
        if _mode == "transformer" and _pipeline is not None:
            results = _pipeline(data.text[:512])
            if isinstance(results, list) and results:
                best = max(results[0] if isinstance(results[0], list) else results,
                           key=lambda x: x["score"])
                label_raw = best["label"].lower()
                confidence = round(float(best["score"]), 3)
                # map model labels to our labels
                label = "depression" if "depress" in label_raw else \
                        "anxiety"    if "anxiety" in label_raw    else \
                        "normal"
                severity = "severe" if confidence > 0.8 else \
                           "moderate" if confidence > 0.5 else "mild"
            else:
                label, confidence, severity = _keyword_classify(data.text)
        else:
            label, confidence, severity = _keyword_classify(data.text)

        rec = RECOMMENDATIONS.get(label, {}).get(severity, "Consult a mental health professional.")
        record_request(SERVICE_KEY, success=True)
        logger.info(f"[mental_health] → {label} | {severity} | conf={confidence} | mode={_mode}")
        return MentalHealthResult(
            classification=label,
            severity=severity,
            confidence=confidence,
            recommendation=rec,
            mode_used=_mode,
            disclaimer="This is a screening tool only. It does not replace professional diagnosis."
        )
    except Exception as e:
        record_request(SERVICE_KEY, success=False)
        logger.error(f"[mental_health] error: {e}")
        raise HTTPException(500, str(e))

@router.get("/health")
def health():
    from utils.logger import get_service_status
    return get_service_status(SERVICE_KEY)
