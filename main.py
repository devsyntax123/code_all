"""
main.py  — Health Diagnosis API
AMD MI300X · Ubuntu GPU DevCloud

Services included:
  #1  Symptom Checker & Triage          → /symptom-checker/predict
  #2  Diabetes Prediction               → /diabetes/predict
  #3  Heart Disease Risk                → /heart-disease/predict
  #6  Stroke Risk Prediction            → /stroke/predict
  #7  Mental Health Sentiment           → /mental-health/analyze
  #9  COVID-19 Symptom Triage           → /covid-triage/predict
  #11 Liver Disease Prediction          → /liver-disease/predict
  #13 Allergy / Cold Checker            → /allergy-cold/predict
  #15 Parkinson's Voice Detection       → /parkinsons/predict-features
                                           /parkinsons/predict-audio
  #16 Thyroid Disease Classifier        → /thyroid/predict

  Status dashboard                      → /status
  OpenAPI docs                          → /docs
"""
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from utils.logger import logger, init_all_services, get_all_status
from utils.model_trainer import train_all

# ── Import all routers ───────────────────────────────────────────────────────
from routers.symptom_checker import router as r_symptom,  load_model as lm_symptom
from routers.diabetes         import router as r_diabetes, load_model as lm_diabetes
from routers.heart_disease    import router as r_heart,    load_model as lm_heart
from routers.stroke           import router as r_stroke,   load_model as lm_stroke
from routers.mental_health    import router as r_mental,   load_model as lm_mental
from routers.covid_triage     import router as r_covid,    load_model as lm_covid
from routers.liver_disease    import router as r_liver,    load_model as lm_liver
from routers.allergy_cold     import router as r_allergy,  load_model as lm_allergy
from routers.parkinsons       import router as r_parkinson,load_model as lm_parkinson
from routers.thyroid          import router as r_thyroid,  load_model as lm_thyroid

# ── Model loading sequence ───────────────────────────────────────────────────
LOADERS = [
    ("symptom_checker",  lm_symptom),
    ("diabetes",         lm_diabetes),
    ("heart_disease",    lm_heart),
    ("stroke_risk",      lm_stroke),
    ("mental_health",    lm_mental),     # tries transformer, falls back gracefully
    ("covid_triage",     lm_covid),
    ("liver_disease",    lm_liver),
    ("allergy_cold",     lm_allergy),
    ("parkinsons_voice", lm_parkinson),
    ("thyroid",          lm_thyroid),
]

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("  Health Diagnosis API — starting up")
    logger.info("=" * 60)

    init_all_services()

    # Train models that don't have saved .joblib yet
    logger.info("Checking / training ML models...")
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, lambda: train_all(force=False))

    # Load all models into memory
    logger.info("Loading models into memory...")
    for name, loader_fn in LOADERS:
        try:
            await loop.run_in_executor(None, loader_fn)
        except Exception as e:
            logger.error(f"Failed to load {name}: {e} — service will return 503")

    status = get_all_status()
    ready  = sum(1 for v in status.values() if v.get("status") == "READY")
    failed = sum(1 for v in status.values() if v.get("status") == "FAILED")
    logger.info(f"Startup complete — {ready} services READY, {failed} FAILED")
    logger.info("API docs available at: http://0.0.0.0:8000/docs")

    yield  # app runs here

    logger.info("Shutting down Health API...")

# ── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Health Diagnosis API",
    description=(
        "Multi-disease diagnostic REST API powered by ML models. "
        "Covers 10 health conditions from basic triage to serious disease prediction. "
        "Built for AMD MI300X GPU DevCloud."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register all routers ─────────────────────────────────────────────────────
app.include_router(r_symptom)
app.include_router(r_diabetes)
app.include_router(r_heart)
app.include_router(r_stroke)
app.include_router(r_mental)
app.include_router(r_covid)
app.include_router(r_liver)
app.include_router(r_allergy)
app.include_router(r_parkinson)
app.include_router(r_thyroid)

# ── Global status dashboard ──────────────────────────────────────────────────
@app.get("/status", tags=["System"], summary="Full service status board")
def get_status():
    """Returns live status of all 10 services: READY / LOADING / FAILED / PENDING."""
    data = get_all_status()
    ready  = [k for k, v in data.items() if v.get("status") == "READY"]
    failed = [k for k, v in data.items() if v.get("status") == "FAILED"]
    return {
        "summary": {
            "total": len(data),
            "ready": len(ready),
            "failed": len(failed),
            "ready_services": ready,
            "failed_services": failed,
        },
        "services": data
    }

@app.get("/", tags=["System"], summary="API root")
def root():
    return {
        "api": "Health Diagnosis API",
        "version": "1.0.0",
        "endpoints": {
            "docs": "/docs",
            "status": "/status",
            "services": {
                "1_symptom_checker":  "POST /symptom-checker/predict",
                "2_diabetes":         "POST /diabetes/predict",
                "3_heart_disease":    "POST /heart-disease/predict",
                "6_stroke":           "POST /stroke/predict",
                "7_mental_health":    "POST /mental-health/analyze",
                "9_covid_triage":     "POST /covid-triage/predict",
                "11_liver_disease":   "POST /liver-disease/predict",
                "13_allergy_cold":    "POST /allergy-cold/predict",
                "15_parkinsons":      "POST /parkinsons/predict-features  |  POST /parkinsons/predict-audio",
                "16_thyroid":         "POST /thyroid/predict",
            }
        }
    }

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception on {request.url}: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error", "error": str(exc)})
