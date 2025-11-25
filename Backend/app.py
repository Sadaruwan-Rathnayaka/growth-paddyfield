from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ---------------------------------------------
# PATHS — match your VS Code project exactly
# ---------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "component"

FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
BEST_MODEL_PATH = MODEL_DIR / "best_growth_model_DecisionTree.joblib"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"   # optional


# ---------------------------------------------
# LOAD ARTIFACTS
# ---------------------------------------------
if not BEST_MODEL_PATH.exists():
    raise FileNotFoundError(
        "best_growth_model_DecisionTree.joblib not found in /component folder!"
    )

model = joblib.load(BEST_MODEL_PATH)

feature_names = joblib.load(FEATURE_NAMES_PATH) if FEATURE_NAMES_PATH.exists() else None
preprocessor = joblib.load(PREPROCESSOR_PATH) if PREPROCESSOR_PATH.exists() else None
label_encoder = joblib.load(LABEL_ENCODER_PATH) if LABEL_ENCODER_PATH.exists() else None

# Manual fallback mapping for numeric targets (0/1)
LABEL_MAP = {
    0: "Not Healthy",
    1: "Healthy"
}


# ---------------------------------------------
# HELPERS
# ---------------------------------------------
def prepare_df(features: dict):
    """
    Convert JSON dict to DataFrame in correct feature order.
    Missing features will be filled with NaN.
    """
    if feature_names:
        ordered = {col: features.get(col, np.nan) for col in feature_names}
        return pd.DataFrame([ordered])
    return pd.DataFrame([features])


def decode_labels(preds):
    """
    Decode numeric labels → human labels.
    1) If label_encoder exists, use it
    2) Otherwise use LABEL_MAP (0→Not Healthy, 1→Healthy)
    """
    preds = np.asarray(preds)

    # 1) Try label encoder first
    if label_encoder is not None:
        try:
            return label_encoder.inverse_transform(preds)
        except Exception:
            pass

    # 2) Fallback: numeric → text via LABEL_MAP
    decoded = []
    for p in preds:
        p_int = int(p)
        decoded.append(LABEL_MAP.get(p_int, str(p_int)))
    return np.array(decoded)


# ---------------------------------------------
# ENDPOINTS
# ---------------------------------------------
@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": BEST_MODEL_PATH.name,
        "feature_names_loaded": feature_names is not None,
        "preprocessor_loaded": preprocessor is not None,
        "label_encoder_loaded": label_encoder is not None
    })


@app.route("/predict", methods=["POST"])
def predict():
    if not request.is_json:
        return jsonify({"error": "Content-Type must be JSON"}), 400

    data = request.get_json()

    if "features" not in data:
        return jsonify({"error": "Missing 'features' in JSON body"}), 400

    # Prepare input dataframe
    df = prepare_df(data["features"])

    # Raw model predictions (e.g. [0] or [1])
    preds = model.predict(df)
    encoded = int(preds[0])

    # Convert to readable labels
    decoded_arr = decode_labels(preds)
    decoded = decoded_arr[0] if len(decoded_arr) > 0 else None

    # Optional: probability scores
    probs = None
    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(df).tolist()
        except Exception:
            probs = None

    return jsonify({
        "success": True,
        # for compatibility with old frontend
        "prediction": decoded,   # "Healthy" / "Not Healthy"
        # main fields your new frontend should use:
        "encoded": encoded,      # 0 or 1
        "label": decoded,        # "Healthy" / "Not Healthy"
        "probabilities": probs
    })


# ---------------------------------------------
# START THE SERVER
# ---------------------------------------------
if __name__ == "__main__":
    # 127.0.0.1 for local browser, 0.0.0.0 for LAN
    app.run(host="0.0.0.0", port=5000, debug=True)
