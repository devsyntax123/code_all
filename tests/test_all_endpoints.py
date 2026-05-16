"""
tests/test_all_endpoints.py
Run: python tests/test_all_endpoints.py [base_url]
Hits every endpoint with sample data and prints a pass/fail table.
"""
import sys
import json
import time
import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
client = httpx.Client(base_url=BASE, timeout=30)

GREEN = "\033[92m"
RED   = "\033[91m"
YELLOW= "\033[93m"
RESET = "\033[0m"
BOLD  = "\033[1m"

results = []

def test(name, method, path, payload=None):
    try:
        if method == "GET":
            r = client.get(path)
        else:
            r = client.post(path, json=payload)
        ok = r.status_code == 200
        results.append((name, ok, r.status_code, r.elapsed.total_seconds()))
        status = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL ({r.status_code}){RESET}"
        print(f"  {status}  {name:<40} {r.elapsed.total_seconds():.2f}s")
        if not ok:
            print(f"         {RED}{r.text[:200]}{RESET}")
    except Exception as e:
        results.append((name, False, "ERR", 0))
        print(f"  {RED}ERR {RESET}  {name:<40} {e}")

print(f"\n{BOLD}Health Diagnosis API — Endpoint Tests{RESET}")
print(f"Target: {BASE}\n")

# Wait for startup
print("Waiting for server readiness...")
for _ in range(30):
    try:
        r = client.get("/status")
        if r.status_code == 200:
            data = r.json()
            ready = data["summary"]["ready"]
            print(f"  {GREEN}Server ready — {ready}/10 services loaded{RESET}\n")
            break
    except Exception:
        pass
    time.sleep(2)

# ── Tests ─────────────────────────────────────────────────────────────────
test("GET /", "GET", "/")
test("GET /status", "GET", "/status")

test("#1 Symptom Checker", "POST", "/symptom-checker/predict", {
    "fever": 1, "cough": 1, "headache": 1, "fatigue": 1,
    "nausea": 0, "vomiting": 0, "diarrhea": 0, "chest_pain": 0,
    "shortness_breath": 0, "sore_throat": 1, "runny_nose": 1,
    "body_ache": 1, "chills": 1, "sweating": 0, "loss_appetite": 0,
    "joint_pain": 0, "abdominal_pain": 0, "itching": 0,
    "yellowish_skin": 0, "dark_urine": 0
})

test("#2 Diabetes", "POST", "/diabetes/predict", {
    "pregnancies": 2, "glucose": 148, "blood_pressure": 72,
    "skin_thickness": 35, "insulin": 0, "bmi": 33.6,
    "diabetes_pedigree": 0.627, "age": 50
})

test("#3 Heart Disease", "POST", "/heart-disease/predict", {
    "age": 63, "sex": 1, "chest_pain": 3, "resting_bp": 145,
    "cholesterol": 233, "fasting_bs": 1, "rest_ecg": 0,
    "max_hr": 150, "exercise_angina": 0, "oldpeak": 2.3,
    "slope": 0, "ca": 0, "thal": 1
})

test("#6 Stroke Risk", "POST", "/stroke/predict", {
    "gender": "Male", "age": 67, "hypertension": 0,
    "heart_disease": 1, "ever_married": "Yes",
    "work_type": "private", "residence_type": "Urban",
    "avg_glucose_level": 228.69, "bmi": 36.6,
    "smoking_status": "formerly_smoked"
})

test("#7 Mental Health", "POST", "/mental-health/analyze", {
    "text": "I feel completely hopeless and empty. I can't sleep and have no motivation to do anything.",
    "patient_age": 28
})

test("#9 COVID Triage", "POST", "/covid-triage/predict", {
    "temperature": 38.9, "cough": 1, "loss_of_taste_smell": 1,
    "shortness_of_breath": 1, "spo2": 93.5, "age": 55,
    "known_contact": 1
})

test("#11 Liver Disease", "POST", "/liver-disease/predict", {
    "age": 45, "gender": "Male",
    "total_bilirubin": 1.8, "direct_bilirubin": 0.9,
    "alkaline_phosphotase": 200, "alamine_aminotransferase": 65,
    "aspartate_aminotransferase": 55, "total_proteins": 6.2,
    "albumin": 3.2, "albumin_globulin_ratio": 0.9
})

test("#13 Allergy/Cold", "POST", "/allergy-cold/predict", {
    "runny_nose": 1, "sneezing": 1, "sore_throat": 0, "body_ache": 0,
    "itchy_eyes": 1, "fever": 0, "nasal_congestion": 1, "fatigue": 0,
    "duration_days": 5
})

test("#15 Parkinson's (features)", "POST", "/parkinsons/predict-features", {
    "mdvp_fo": 119.99, "mdvp_fhi": 157.3, "mdvp_flo": 74.9,
    "mdvp_jitter_pct": 0.00784, "mdvp_jitter_abs": 0.00007,
    "mdvp_rap": 0.0037, "mdvp_ppq": 0.0041, "jitter_ddp": 0.0111,
    "mdvp_shimmer": 0.04374, "mdvp_shimmer_db": 0.426,
    "shimmer_apq3": 0.02182, "shimmer_apq5": 0.0313,
    "mdvp_apq": 0.02971, "shimmer_dda": 0.06545,
    "nhr": 0.02211, "hnr": 21.033,
    "rpde": 0.414783, "dfa": 0.815285,
    "spread1": -4.81303, "spread2": 0.266482,
    "d2": 2.30177, "ppe": 0.284654
})

test("#16 Thyroid", "POST", "/thyroid/predict", {
    "tsh": 8.5, "t3": 1.2, "t4": 3.8, "t4u": 0.9,
    "fti": 72, "age": 45, "sex": "Female", "on_thyroxine": 0
})

# ── Summary ────────────────────────────────────────────────────────────────
passed = sum(1 for _, ok, _, _ in results if ok)
total  = len(results)
print(f"\n{BOLD}Results: {passed}/{total} passed{RESET}")
if passed == total:
    print(f"{GREEN}All endpoints operational!{RESET}")
else:
    failed = [(n, s) for n, ok, s, _ in results if not ok]
    print(f"{RED}Failed: {failed}{RESET}")
