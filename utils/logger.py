"""
utils/logger.py  —  Central logging + service status tracker
Every service writes its status here. GET /status shows the full board.
"""
import os
import json
import time
from datetime import datetime
from pathlib import Path
from loguru import logger

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

STATUS_FILE = LOG_DIR / "service_status.json"

logger.remove()
logger.add(
    LOG_DIR / "health_api_{time:YYYY-MM-DD}.log",
    rotation="00:00",
    retention="7 days",
    level="DEBUG",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} | {message}",
    enqueue=True,
)
logger.add(
    lambda msg: print(msg, end=""),
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <cyan>{name}</cyan> | {message}",
    colorize=True,
)

# ── Service registry ────────────────────────────────────────────────────────
_SERVICES = {
    "symptom_checker":     {"id": 1,  "name": "Symptom Checker & Triage"},
    "diabetes":            {"id": 2,  "name": "Diabetes Prediction"},
    "heart_disease":       {"id": 3,  "name": "Heart Disease Risk"},
    "stroke_risk":         {"id": 6,  "name": "Stroke Risk Prediction"},
    "mental_health":       {"id": 7,  "name": "Mental Health Sentiment"},
    "covid_triage":        {"id": 9,  "name": "COVID-19 Symptom Triage"},
    "liver_disease":       {"id": 11, "name": "Liver Disease Prediction"},
    "allergy_cold":        {"id": 13, "name": "Allergy / Cold Checker"},
    "parkinsons_voice":    {"id": 15, "name": "Parkinson's Voice Detection"},
    "thyroid":             {"id": 16, "name": "Thyroid Disease Classifier"},
}

def _load_status() -> dict:
    if STATUS_FILE.exists():
        try:
            return json.loads(STATUS_FILE.read_text())
        except Exception:
            pass
    return {}

def _save_status(data: dict):
    STATUS_FILE.write_text(json.dumps(data, indent=2))

def init_all_services():
    """Called at startup — marks every service as PENDING."""
    data = _load_status()
    for key, meta in _SERVICES.items():
        if key not in data:
            data[key] = {
                "id": meta["id"],
                "name": meta["name"],
                "status": "PENDING",
                "model_loaded": False,
                "last_inference": None,
                "total_requests": 0,
                "errors": 0,
                "started_at": None,
                "message": "Not yet loaded",
            }
    _save_status(data)
    return data

def mark_loading(service_key: str):
    data = _load_status()
    if service_key in data:
        data[service_key]["status"] = "LOADING"
        data[service_key]["started_at"] = datetime.now().isoformat()
        data[service_key]["message"] = "Model loading..."
        _save_status(data)
    logger.info(f"[{service_key}] Status → LOADING")

def mark_ready(service_key: str, message: str = "Model loaded and ready"):
    data = _load_status()
    if service_key in data:
        data[service_key]["status"] = "READY"
        data[service_key]["model_loaded"] = True
        data[service_key]["message"] = message
        _save_status(data)
    logger.success(f"[{service_key}] Status → READY  ({message})")

def mark_failed(service_key: str, error: str):
    data = _load_status()
    if service_key in data:
        data[service_key]["status"] = "FAILED"
        data[service_key]["model_loaded"] = False
        data[service_key]["message"] = f"ERROR: {error}"
        data[service_key]["errors"] += 1
        _save_status(data)
    logger.error(f"[{service_key}] Status → FAILED  ({error})")

def record_request(service_key: str, success: bool = True):
    data = _load_status()
    if service_key in data:
        data[service_key]["total_requests"] += 1
        data[service_key]["last_inference"] = datetime.now().isoformat()
        if not success:
            data[service_key]["errors"] += 1
        _save_status(data)

def get_all_status() -> dict:
    return _load_status()

def get_service_status(service_key: str) -> dict:
    data = _load_status()
    return data.get(service_key, {"status": "UNKNOWN"})
