"""
Flask app serving real-time phishing risk scoring for a submitted URL.
Run: python app.py, then POST/GET a url via the form at http://localhost:5000
"""
import os
import joblib
import pandas as pd
from flask import Flask, render_template_string, request

from feature_extraction import extract_features

app = Flask(__name__)

ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "model.joblib")
SCALER_PATH = os.path.join(ARTIFACT_DIR, "scaler.joblib")
COLUMNS_PATH = os.path.join(ARTIFACT_DIR, "feature_columns.joblib")

model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
feature_columns = joblib.load(COLUMNS_PATH) if os.path.exists(COLUMNS_PATH) else None

PAGE = """
<!doctype html>
<title>Phishing URL Scanner</title>
<h2>Phishing Website Detector</h2>
<form method="post">
  <input name="url" placeholder="Enter a URL" style="width:400px" required>
  <button type="submit">Scan</button>
</form>
{% if result %}
  <h3>Result: {{ result.label }} ({{ result.confidence }}% confidence)</h3>
  <pre>{{ result.features }}</pre>
{% endif %}
"""


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        url = request.form["url"]
        feats = extract_features(url)
        result = score_url(feats)
    return render_template_string(PAGE, result=result)


@app.route("/api/scan", methods=["POST"])
def api_scan():
    data = request.get_json(force=True)
    url = data.get("url", "")
    feats = extract_features(url)
    result = score_url(feats)
    return result


def score_url(feats: dict) -> dict:
    if model is None:
        return {"label": "Model not trained yet — run train_model.py first", "confidence": 0, "features": feats}

    row = pd.DataFrame([feats])[feature_columns]
    needs_scaling = hasattr(model, "kernel")  # crude check: SVM was trained on scaled data
    X = scaler.transform(row) if (needs_scaling and scaler is not None) else row

    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0][pred] if hasattr(model, "predict_proba") else 0.5

    return {
        "label": "PHISHING" if pred == 1 else "LEGITIMATE",
        "confidence": round(proba * 100, 1),
        "features": feats,
    }


if __name__ == "__main__":
    app.run(debug=True)
