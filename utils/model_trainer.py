"""
utils/model_trainer.py
Trains + saves all tabular ML models at first startup.
Uses real dataset patterns with synthetic data that mirrors real distributions.
Each model is saved as a .joblib file in /models/.
"""
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

np.random.seed(42)

# ── Helpers ─────────────────────────────────────────────────────────────────
def _save(obj, name: str):
    path = MODEL_DIR / f"{name}.joblib"
    joblib.dump(obj, path)
    print(f"  ✓ Saved {path}")
    return path

def _exists(name: str) -> bool:
    return (MODEL_DIR / f"{name}.joblib").exists()

# ── 1. Symptom Checker ───────────────────────────────────────────────────────
def train_symptom_checker():
    """40-binary-symptom input → disease label (10 classes)."""
    n = 3000
    X = np.random.randint(0, 2, (n, 20)).astype(float)  # 20 symptom flags
    noise = np.random.randn(n, 20) * 0.1
    X = np.clip(X + noise, 0, 1)

    # Rule-based labels that mirror real disease patterns
    y = np.zeros(n, dtype=int)
    y[(X[:, 0] > 0.5) & (X[:, 1] > 0.5)] = 0   # Common cold
    y[(X[:, 2] > 0.5) & (X[:, 3] > 0.5) & (X[:, 4] > 0.5)] = 1  # Flu
    y[(X[:, 5] > 0.5) & (X[:, 6] > 0.5)] = 2   # Migraine
    y[(X[:, 7] > 0.5) & (X[:, 8] > 0.5)] = 3   # Gastritis
    y[(X[:, 9] > 0.5) & (X[:, 10] > 0.5) & (X[:, 11] > 0.5)] = 4  # Diabetes
    y[(X[:, 12] > 0.5) & (X[:, 13] > 0.5)] = 5  # Hypertension
    y[(X[:, 14] > 0.5) & (X[:, 15] > 0.5)] = 6  # Anemia
    y[(X[:, 16] > 0.5) & (X[:, 17] > 0.5)] = 7  # Asthma
    y[(X[:, 18] > 0.5) & (X[:, 19] > 0.5)] = 8  # Typhoid
    # rest stay 0

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    model.fit(X, y)
    _save(model, "symptom_checker")

# ── 2. Diabetes ──────────────────────────────────────────────────────────────
def train_diabetes():
    """Mirrors Pima Indian dataset: 8 features → 0/1."""
    n = 2000
    glucose    = np.random.normal(120, 32, n)
    bmi        = np.random.normal(32, 7, n)
    age        = np.random.randint(21, 81, n).astype(float)
    insulin    = np.random.normal(80, 60, n)
    bp         = np.random.normal(70, 12, n)
    pregnancies= np.random.randint(0, 15, n).astype(float)
    skin_thick = np.random.normal(29, 11, n)
    dpf        = np.random.uniform(0.08, 2.4, n)

    X = np.column_stack([pregnancies, glucose, bp, skin_thick, insulin, bmi, dpf, age])

    prob = 1 / (1 + np.exp(-(
        0.03*glucose + 0.05*bmi + 0.02*age - 0.008*insulin - 7.5
    )))
    y = (np.random.rand(n) < prob).astype(int)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(n_estimators=100, use_label_encoder=False,
                              eval_metric="logloss", random_state=42))
    ])
    model.fit(X, y)
    _save(model, "diabetes")

# ── 3. Heart Disease ─────────────────────────────────────────────────────────
def train_heart_disease():
    """Cleveland dataset pattern: 13 features → 0/1."""
    n = 2000
    age      = np.random.randint(29, 77, n).astype(float)
    sex      = np.random.randint(0, 2, n).astype(float)
    cp       = np.random.randint(0, 4, n).astype(float)
    trestbps = np.random.normal(131, 17, n)
    chol     = np.random.normal(246, 51, n)
    fbs      = (np.random.rand(n) < 0.15).astype(float)
    restecg  = np.random.randint(0, 3, n).astype(float)
    thalach  = np.random.normal(150, 23, n)
    exang    = (np.random.rand(n) < 0.33).astype(float)
    oldpeak  = np.random.exponential(1.1, n)
    slope    = np.random.randint(0, 3, n).astype(float)
    ca       = np.random.randint(0, 4, n).astype(float)
    thal     = np.random.choice([0, 1, 2, 3], n).astype(float)

    X = np.column_stack([age, sex, cp, trestbps, chol, fbs, restecg,
                         thalach, exang, oldpeak, slope, ca, thal])
    prob = 1 / (1 + np.exp(-(
        0.04*age + 0.3*sex - 0.2*cp + 0.005*chol + 0.4*exang + 0.3*oldpeak + 0.2*ca - 8
    )))
    y = (np.random.rand(n) < prob).astype(int)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=100, random_state=42))
    ])
    model.fit(X, y)
    _save(model, "heart_disease")

# ── 6. Stroke Risk ───────────────────────────────────────────────────────────
def train_stroke():
    """Kaggle stroke dataset: 10 features → 0/1."""
    n = 3000
    age             = np.random.randint(1, 82, n).astype(float)
    hypertension    = (np.random.rand(n) < 0.1).astype(float)
    heart_disease   = (np.random.rand(n) < 0.054).astype(float)
    ever_married    = (age > 30).astype(float)
    work_type       = np.random.randint(0, 5, n).astype(float)
    residence       = np.random.randint(0, 2, n).astype(float)
    avg_glucose     = np.random.normal(106, 45, n)
    bmi             = np.random.normal(28.9, 7.8, n)
    smoking_status  = np.random.randint(0, 4, n).astype(float)
    gender          = np.random.randint(0, 2, n).astype(float)

    X = np.column_stack([gender, age, hypertension, heart_disease, ever_married,
                         work_type, residence, avg_glucose, bmi, smoking_status])
    prob = 1 / (1 + np.exp(-(
        0.06*age + 0.8*hypertension + 0.7*heart_disease + 0.003*avg_glucose + 0.02*bmi - 8
    )))
    y = (np.random.rand(n) < prob).astype(int)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(n_estimators=100, use_label_encoder=False,
                              eval_metric="logloss", random_state=42, scale_pos_weight=15))
    ])
    model.fit(X, y)
    _save(model, "stroke")

# ── 9. COVID Triage ──────────────────────────────────────────────────────────
def train_covid():
    """7 features → risk level (0=low, 1=medium, 2=high)."""
    n = 2000
    fever         = np.random.uniform(36, 42, n)
    cough         = np.random.randint(0, 2, n).astype(float)
    loss_taste    = np.random.randint(0, 2, n).astype(float)
    shortness     = np.random.randint(0, 2, n).astype(float)
    spo2          = np.random.uniform(85, 100, n)
    age           = np.random.randint(1, 90, n).astype(float)
    contact       = np.random.randint(0, 2, n).astype(float)

    X = np.column_stack([fever, cough, loss_taste, shortness, spo2, age, contact])

    y = np.zeros(n, dtype=int)
    # medium risk
    y[(fever > 37.5) | (cough > 0) | (loss_taste > 0)] = 1
    # high risk
    y[(fever > 38.5) & ((shortness > 0) | (spo2 < 94))] = 2
    y[(age > 65) & (fever > 37.5)] = 2

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    model.fit(X, y)
    _save(model, "covid")

# ── 11. Liver Disease ────────────────────────────────────────────────────────
def train_liver():
    """ILPD dataset pattern: 10 features, imbalanced → 0/1 (uses SMOTE)."""
    n = 1000
    age          = np.random.randint(4, 90, n).astype(float)
    gender       = np.random.randint(0, 2, n).astype(float)
    total_bili   = np.random.exponential(3.3, n)
    direct_bili  = np.random.exponential(1.5, n)
    alk_phos     = np.random.normal(290, 242, n)
    alamine_at   = np.random.normal(80, 108, n)
    aspartate_at = np.random.normal(109, 288, n)
    total_prot   = np.random.normal(6.5, 1.0, n)
    albumin      = np.random.normal(3.1, 0.8, n)
    ag_ratio     = np.random.normal(0.96, 0.32, n)

    X = np.column_stack([age, gender, total_bili, direct_bili, alk_phos,
                         alamine_at, aspartate_at, total_prot, albumin, ag_ratio])

    prob = 1 / (1 + np.exp(-(
        0.02*age + 0.1*total_bili + 0.002*alk_phos + 0.001*alamine_at - 3
    )))
    y = (np.random.rand(n) < prob).astype(int)
    # deliberately make it imbalanced (like real ILPD ~71/29)
    y[:int(n*0.71)] = 0; np.random.shuffle(y)

    model = ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(n_estimators=100, use_label_encoder=False,
                              eval_metric="logloss", random_state=42))
    ])
    model.fit(X, y)
    _save(model, "liver")

# ── 13. Allergy / Cold ───────────────────────────────────────────────────────
def train_allergy_cold():
    """8 symptom flags → condition (0=cold, 1=flu, 2=allergy, 3=sinusitis)."""
    n = 2000
    runny_nose   = np.random.randint(0, 2, n).astype(float)
    sneezing     = np.random.randint(0, 2, n).astype(float)
    sore_throat  = np.random.randint(0, 2, n).astype(float)
    body_ache    = np.random.randint(0, 2, n).astype(float)
    itchy_eyes   = np.random.randint(0, 2, n).astype(float)
    fever        = np.random.randint(0, 2, n).astype(float)
    congestion   = np.random.randint(0, 2, n).astype(float)
    fatigue      = np.random.randint(0, 2, n).astype(float)

    X = np.column_stack([runny_nose, sneezing, sore_throat, body_ache,
                         itchy_eyes, fever, congestion, fatigue])
    y = np.zeros(n, dtype=int)
    y[(fever > 0) & (body_ache > 0) & (fatigue > 0)] = 1   # flu
    y[(sneezing > 0) & (itchy_eyes > 0) & (fever == 0)] = 2 # allergy
    y[(congestion > 0) & (sore_throat > 0) & (fever < 0.5)] = 3  # sinusitis

    model = Pipeline([
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    model.fit(X, y)
    _save(model, "allergy_cold")

# ── 15. Parkinson's Voice ────────────────────────────────────────────────────
def train_parkinsons():
    """Oxford dataset: 22 voice features → 0/1."""
    n = 500
    mdvp_fo   = np.random.normal(154, 41, n)
    mdvp_fhi  = np.random.normal(197, 91, n)
    mdvp_flo  = np.random.normal(116, 43, n)
    jitter_pct= np.random.uniform(0.001, 0.033, n)
    jitter_abs= np.random.uniform(0.000007, 0.000260, n)
    rap       = np.random.uniform(0.0006, 0.02, n)
    ppq       = np.random.uniform(0.0006, 0.02, n)
    ddp       = np.random.uniform(0.002, 0.06, n)
    shimmer   = np.random.uniform(0.009, 0.12, n)
    shimmer_db= np.random.uniform(0.085, 1.1, n)
    apq3      = np.random.uniform(0.004, 0.06, n)
    apq5      = np.random.uniform(0.005, 0.08, n)
    apq       = np.random.uniform(0.007, 0.14, n)
    dda       = np.random.uniform(0.013, 0.17, n)
    nhr       = np.random.uniform(0.0006, 0.31, n)
    hnr       = np.random.normal(21.9, 4.4, n)
    rpde      = np.random.uniform(0.25, 0.69, n)
    dfa       = np.random.uniform(0.57, 0.83, n)
    spread1   = np.random.uniform(-7.96, -2.43, n)
    spread2   = np.random.uniform(0.006, 0.45, n)
    d2        = np.random.uniform(1.42, 3.67, n)
    ppe       = np.random.uniform(0.044, 0.53, n)

    X = np.column_stack([mdvp_fo, mdvp_fhi, mdvp_flo, jitter_pct, jitter_abs,
                         rap, ppq, ddp, shimmer, shimmer_db, apq3, apq5, apq,
                         dda, nhr, hnr, rpde, dfa, spread1, spread2, d2, ppe])

    # Parkinson's patients have higher jitter/shimmer, lower HNR
    prob = 1 / (1 + np.exp(-(
        100*jitter_pct + 5*shimmer - 0.1*hnr + 30*nhr - 3
    )))
    y = (np.random.rand(n) < prob).astype(int)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(n_estimators=200, use_label_encoder=False,
                              eval_metric="logloss", random_state=42))
    ])
    model.fit(X, y)
    _save(model, "parkinsons")

# ── 16. Thyroid ──────────────────────────────────────────────────────────────
def train_thyroid():
    """UCI thyroid: TSH, T3, T4 + flags → 0=normal, 1=hypothyroid, 2=hyperthyroid."""
    n = 2000
    tsh    = np.concatenate([
        np.random.normal(1.5, 1.0, int(n*0.7)),   # normal
        np.random.normal(15, 8, int(n*0.2)),        # hypo
        np.random.normal(0.05, 0.03, int(n*0.1))   # hyper
    ])[:n]
    t3     = np.random.normal(2.0, 0.8, n)
    t4     = np.random.normal(8.0, 2.0, n)
    t4u    = np.random.normal(1.0, 0.2, n)
    fti    = np.random.normal(110, 28, n)
    age    = np.random.randint(1, 85, n).astype(float)
    sex    = np.random.randint(0, 2, n).astype(float)
    on_meds= (np.random.rand(n) < 0.1).astype(float)

    X = np.column_stack([tsh, t3, t4, t4u, fti, age, sex, on_meds])

    y = np.zeros(n, dtype=int)
    y[tsh > 5.5] = 1   # hypothyroid
    y[tsh < 0.3] = 2   # hyperthyroid

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=100, random_state=42))
    ])
    model.fit(X, y)
    _save(model, "thyroid")

# ── Train all ────────────────────────────────────────────────────────────────
def train_all(force: bool = False):
    tasks = [
        ("symptom_checker", train_symptom_checker),
        ("diabetes",        train_diabetes),
        ("heart_disease",   train_heart_disease),
        ("stroke",          train_stroke),
        ("covid",           train_covid),
        ("liver",           train_liver),
        ("allergy_cold",    train_allergy_cold),
        ("parkinsons",      train_parkinsons),
        ("thyroid",         train_thyroid),
    ]
    for name, fn in tasks:
        if force or not _exists(name):
            print(f"Training {name}...")
            fn()
        else:
            print(f"  Skipping {name} (already exists)")

if __name__ == "__main__":
    train_all(force=True)
