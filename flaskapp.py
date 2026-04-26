"""
app.py  (Flask backend — port 5000)
REST API exposing the trained Employee Turnover models.

Endpoints
─────────
GET  /api/health            → service status
GET  /api/models/metrics    → accuracy, F1, AUC, CV scores for all models
GET  /api/features          → feature coefficients per model
POST /api/predict           → single-employee prediction
POST /api/predict/batch     → CSV upload, bulk predictions

Run:
    python backend/app.py
"""

import io
import json
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

# ── Bootstrap ────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # allow Streamlit (different port) to call us

MODELS_DIR = Path(__file__).parent / "saved_models"
METRICS_PATH = MODELS_DIR / "metrics.json"

if not METRICS_PATH.exists():
    raise RuntimeError(
        "metrics.json not found. Run  python backend/train.py  first."
    )

with open(METRICS_PATH) as f:
    META = json.load(f)

FEATURES = META["features"]

MODELS = {}
for name in ("Baseline", "Lasso", "Ridge"):
    pkl = MODELS_DIR / f"{name.lower()}_model.pkl"
    with open(pkl, "rb") as f:
        MODELS[name] = pickle.load(f)

print(f"Loaded models: {list(MODELS.keys())}")
print(f"Features ({len(FEATURES)}): {FEATURES}")


# ── Helpers ──────────────────────────────────────────────────────────────────
def _row_to_df(data: dict) -> pd.DataFrame:
    """Convert a JSON payload to a single-row DataFrame with correct columns."""
    row = {feat: [data.get(feat, 0)] for feat in FEATURES}
    return pd.DataFrame(row)


def _predict_all(df_input: pd.DataFrame) -> dict:
    """Run all three models and return predictions + probabilities."""
    results = {}
    for name, model in MODELS.items():
        preds   = model.predict(df_input).tolist()
        probas  = model.predict_proba(df_input)[:, 1].tolist()
        results[name] = {"predictions": preds, "probabilities": probas}
    return results


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models_loaded": list(MODELS.keys())})


@app.route("/api/models/metrics", methods=["GET"])
def model_metrics():
    """Return pre-computed evaluation metrics for all three models."""
    return jsonify(META["metrics"])


@app.route("/api/features", methods=["GET"])
def feature_importance():
    """Return logistic regression coefficients (feature importance proxy)."""
    model_name = request.args.get("model", "Baseline")
    if model_name not in MODELS:
        return jsonify({"error": f"Unknown model '{model_name}'"}), 400

    coefficients = META["metrics"][model_name]["coefficients"]
    sorted_coeff = dict(
        sorted(coefficients.items(), key=lambda kv: abs(kv[1]), reverse=True)
    )
    return jsonify({"model": model_name, "coefficients": sorted_coeff})


@app.route("/api/predict", methods=["POST"])
def predict_single():
    """
    Predict turnover for a single employee.
    Expects JSON body with feature values; unknown features default to 0.
    Query param: ?model=Baseline|Lasso|Ridge  (default: Baseline)
    """
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "Empty request body"}), 400

    model_name = request.args.get("model", "Baseline")
    if model_name not in MODELS:
        return jsonify({"error": f"Unknown model '{model_name}'"}), 400

    df_input = _row_to_df(data)
    model    = MODELS[model_name]
    pred     = int(model.predict(df_input)[0])
    proba    = float(model.predict_proba(df_input)[0, 1])

    return jsonify({
        "model":       model_name,
        "prediction":  pred,           # 0 = stays, 1 = leaves
        "label":       "Will Leave" if pred == 1 else "Will Stay",
        "probability": round(proba, 4),
        "risk_level":  "High" if proba > 0.6 else "Medium" if proba > 0.35 else "Low",
    })


@app.route("/api/predict/batch", methods=["POST"])
def predict_batch():
    """
    Bulk prediction from an uploaded CSV file.
    Form field: file=<csv>
    Query param: ?model=Baseline|Lasso|Ridge  (default: Baseline)
    Returns: JSON with predictions, probabilities, and summary stats.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Field name must be 'file'."}), 400

    model_name = request.args.get("model", "Baseline")
    if model_name not in MODELS:
        return jsonify({"error": f"Unknown model '{model_name}'"}), 400

    raw = request.files["file"].read()
    try:
        df_input = pd.read_csv(io.StringIO(raw.decode("utf-8")))
    except Exception as e:
        return jsonify({"error": f"Could not parse CSV: {e}"}), 400

    # Keep only known feature columns; fill missing with 0
    for col in FEATURES:
        if col not in df_input.columns:
            df_input[col] = 0
    df_features = df_input[FEATURES]

    model  = MODELS[model_name]
    preds  = model.predict(df_features).tolist()
    probas = model.predict_proba(df_features)[:, 1].tolist()

    rows = []
    for i, (pred, prob) in enumerate(zip(preds, probas)):
        rows.append({
            "row":         i + 1,
            "prediction":  pred,
            "label":       "Will Leave" if pred == 1 else "Will Stay",
            "probability": round(prob, 4),
            "risk_level":  "High" if prob > 0.6 else "Medium" if prob > 0.35 else "Low",
        })

    total     = len(rows)
    at_risk   = sum(1 for r in rows if r["prediction"] == 1)
    return jsonify({
        "model":    model_name,
        "total":    total,
        "at_risk":  at_risk,
        "retained": total - at_risk,
        "risk_pct": round(at_risk / total * 100, 2) if total else 0,
        "results":  rows,
    })


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
