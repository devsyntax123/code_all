# Health Diagnosis API
**AMD MI300X · Ubuntu GPU DevCloud · FastAPI**

10 disease prediction services exposed as REST endpoints.

## Services

| # | Endpoint | Disease | Severity |
|---|----------|---------|----------|
| 1 | `POST /symptom-checker/predict` | General symptom → disease triage | Normal |
| 2 | `POST /diabetes/predict` | Diabetes prediction | Medium |
| 3 | `POST /heart-disease/predict` | Heart disease risk | Serious |
| 6 | `POST /stroke/predict` | Stroke risk | Serious |
| 7 | `POST /mental-health/analyze` | Mental health sentiment | Medium |
| 9 | `POST /covid-triage/predict` | COVID-19 triage | Medium |
| 11 | `POST /liver-disease/predict` | Liver disease | Medium |
| 13 | `POST /allergy-cold/predict` | Allergy/Cold/Flu/Sinusitis | Normal |
| 15 | `POST /parkinsons/predict-features` | Parkinson's (voice features) | Medium |
| 15 | `POST /parkinsons/predict-audio` | Parkinson's (audio file upload) | Medium |
| 16 | `POST /thyroid/predict` | Thyroid disease | Medium |

---

## Deploy (Direct — Recommended)

```bash
# Clone / copy project to your droplet
cd health_api

# Run deploy script (handles venv, ROCm PyTorch, deps, model training, server start)
bash deploy.sh
```

That's it. Script:
1. Installs system deps
2. Creates Python 3.11 venv
3. Installs PyTorch with ROCm 6.2 (for AMD MI300X)
4. Installs all Python packages
5. Trains + saves all ML models (first run only, ~2 min)
6. Starts uvicorn in background on port 8000

---

## Deploy (Docker)

```bash
docker compose up -d --build
```

---

## Verify

```bash
# Check all services are READY
curl http://localhost:8000/status | python3 -m json.tool

# Run full endpoint test suite
python tests/test_all_endpoints.py http://localhost:8000

# View live logs
tail -f logs/health_api_$(date +%Y-%m-%d).log
```

---

## API Docs
- Swagger UI: http://YOUR_DROPLET_IP:8000/docs
- ReDoc:      http://YOUR_DROPLET_IP:8000/redoc

---

## Sample Requests

**Diabetes:**
```bash
curl -X POST http://localhost:8000/diabetes/predict \
  -H "Content-Type: application/json" \
  -d '{"pregnancies":2,"glucose":148,"blood_pressure":72,"skin_thickness":35,"insulin":0,"bmi":33.6,"diabetes_pedigree":0.627,"age":50}'
```

**COVID Triage:**
```bash
curl -X POST http://localhost:8000/covid-triage/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature":38.9,"cough":1,"loss_of_taste_smell":1,"shortness_of_breath":1,"spo2":93.5,"age":55,"known_contact":1}'
```

**Mental Health:**
```bash
curl -X POST http://localhost:8000/mental-health/analyze \
  -H "Content-Type: application/json" \
  -d '{"text":"I feel completely hopeless and have no energy to do anything","patient_age":28}'
```

**Parkinson's Audio Upload:**
```bash
curl -X POST http://localhost:8000/parkinsons/predict-audio \
  -F "file=@voice_sample.wav"
```

---

## Notes

- **Mental Health (#7):** Tries to load `DistilRoBERTa` from HuggingFace on startup. If the model download fails or torch isn't available, it falls back to keyword-based NLP automatically — service always stays up.
- **Parkinson's audio:** Requires `librosa`. If not available, use `/predict-features` with the 22 numeric voice measurements instead.
- **Models:** All tabular ML models (sklearn/XGBoost) are trained on first startup and saved to `./models/`. Subsequent restarts load from disk instantly (~1s each).
- **Logs:** Daily rotating logs in `./logs/`. Service request counts and status tracked in `logs/service_status.json`.

---

## Project Structure

```
health_api/
├── main.py                  # FastAPI app + lifespan (trains + loads all models)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── deploy.sh                # One-command deploy script
├── routers/
│   ├── symptom_checker.py   # Service #1
│   ├── diabetes.py          # Service #2
│   ├── heart_disease.py     # Service #3
│   ├── stroke.py            # Service #6
│   ├── mental_health.py     # Service #7
│   ├── covid_triage.py      # Service #9
│   ├── liver_disease.py     # Service #11
│   ├── allergy_cold.py      # Service #13
│   ├── parkinsons.py        # Service #15
│   └── thyroid.py           # Service #16
├── utils/
│   ├── logger.py            # Loguru logger + service status tracker
│   └── model_trainer.py     # Trains + saves all 10 ML models
├── models/                  # Saved .joblib model files (auto-created)
├── logs/                    # Daily log files + service_status.json
└── tests/
    └── test_all_endpoints.py  # Full test suite
```
