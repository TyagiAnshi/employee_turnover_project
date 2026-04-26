"""
train.py
Trains three Logistic Regression variants on the Employee Turnover dataset
and persists them to saved_models/ as .pkl files plus metrics.json.

Run once before starting the Flask server:
    python backend/train.py
"""

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CSV_PATH   = Path(__file__).parent / "employee_turnover.csv"
MODELS_DIR = Path(__file__).parent / "saved_models"
MODELS_DIR.mkdir(exist_ok=True)

# ── Load & split ────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
X  = df.drop("Employee_Turnover", axis=1)
y  = df["Employee_Turnover"]
FEATURES = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Model definitions (sklearn 1.8+ compatible) ──────────────────────────────
# Using Pipeline with StandardScaler improves convergence significantly.
# Lasso uses l1_ratio=1, Ridge uses l1_ratio=0 (new API, penalty deprecated).
MODELS = {
    "Baseline": Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(
            max_iter=1000, random_state=42,
            class_weight="balanced",
        )),
    ]),
    "Lasso": Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(
            solver="saga", l1_ratio=1.0, C=0.5,
            max_iter=1000, random_state=42,
            class_weight="balanced",
        )),
    ]),
    "Ridge": Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(
            solver="saga", l1_ratio=0.0, C=1.0,
            max_iter=1000, random_state=42,
            class_weight="balanced",
        )),
    ]),
}

all_metrics = {}

for name, model in MODELS.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    cv_scores = cross_val_score(model, X, y, cv=5, scoring="f1")

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
        "cv_f1_mean":round(cv_scores.mean(), 4),
        "cv_f1_std": round(cv_scores.std(), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True
        ),
        "coefficients": dict(zip(FEATURES, model.named_steps["clf"].coef_[0].tolist())),
    }
    all_metrics[name] = metrics

    pkl_path = MODELS_DIR / f"{name.lower()}_model.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(model, f)

    print(f"[{name:8s}] acc={metrics['accuracy']:.4f}  f1={metrics['f1']:.4f}  "
          f"auc={metrics['roc_auc']:.4f}  → saved {pkl_path.name}")

# ── Save feature list & metrics ──────────────────────────────────────────────
meta = {"features": FEATURES, "metrics": all_metrics}
with open(MODELS_DIR / "metrics.json", "w") as f:
    json.dump(meta, f, indent=2)

print(f"\nAll models + metrics saved to {MODELS_DIR}/")
