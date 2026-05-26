from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import os
import io
import json
from PIL import Image

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================================================
# LOAD SOIL MODEL  (folder with config.json + model.weights.h5)
# =========================================================
from tensorflow.keras.models import model_from_json

soil_folder = os.path.join(BASE_DIR, "soil_mobilenet_best.keras")

with open(os.path.join(soil_folder, "config.json"), "r") as f:
    soil_config = json.load(f)

soil_model = model_from_json(json.dumps(soil_config))
soil_model.load_weights(os.path.join(soil_folder, "model.weights.h5"))
print("✓ Soil model loaded from folder")

# =========================================================
# LOAD PLANT MODEL  (single .keras file)
# =========================================================
from tensorflow.keras.models import load_model

plant_model = load_model(os.path.join(BASE_DIR, "plant_classifier.keras"))
print("✓ Plant model loaded")

# =========================================================
# CLASSES & COEFFICIENTS
# =========================================================
SOIL_CLASSES = ["soil1_sandy", "soil2_loamy", "soil3_clay"]
SOIL_RETENTION = {"soil1_sandy": 0.6, "soil2_loamy": 1.0, "soil3_clay": 1.5}

PLANT_CLASSES = [
    "cat1_drought_succulent",
    "cat2_low_ornamental",
    "cat3_moderate_shrub",
    "cat4_highwater_fern_tropical",
    "cat5_herbs_medicinal",
    "cat6_fruiting_vegetable"
]
PLANT_KC = {
    "cat1_drought_succulent":       0.4,
    "cat2_low_ornamental":          0.6,
    "cat3_moderate_shrub":          0.85,
    "cat4_highwater_fern_tropical": 1.1,
    "cat5_herbs_medicinal":         1.1,
    "cat6_fruiting_vegetable":      1.3,
}

# =========================================================
# HELPER
# =========================================================
def predict_from_bytes(model, file_bytes, class_names):
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr, verbose=0)[0]
    best  = int(np.argmax(preds))
    return {
        "best_class":  class_names[best],
        "confidence":  round(float(preds[best]) * 100, 2),
        "predictions": {c: round(float(p) * 100, 2)
                        for c, p in zip(class_names, preds)}
    }

# =========================================================
# ROUTES
# =========================================================
@app.route("/health")
def health():
    return jsonify({"status": "ok"})

@app.route("/")
def index():
    return send_file(os.path.join(BASE_DIR, "index.html"))

@app.route("/analyze", methods=["POST"])
def analyze():
    if "plant_image" not in request.files or "soil_image" not in request.files:
        return jsonify({"error": "Send both plant_image and soil_image"}), 400

    plant_bytes = request.files["plant_image"].read()
    soil_bytes  = request.files["soil_image"].read()

    plant_result = predict_from_bytes(plant_model, plant_bytes, PLANT_CLASSES)
    soil_result  = predict_from_bytes(soil_model,  soil_bytes,  SOIL_CLASSES)

    plant_preds  = [plant_result["predictions"][c] / 100 for c in PLANT_CLASSES]
    weighted_kc  = sum(p * PLANT_KC[c] for c, p in zip(PLANT_CLASSES, plant_preds))

    soil_preds   = [soil_result["predictions"][c] / 100 for c in SOIL_CLASSES]
    weighted_ret = sum(p * SOIL_RETENTION[c] for c, p in zip(SOIL_CLASSES, soil_preds))

    irrigation_index = weighted_kc / weighted_ret

    if irrigation_index < 0.7:
        recommendation = "Low irrigation requirement"
    elif irrigation_index < 1.1:
        recommendation = "Moderate irrigation requirement"
    else:
        recommendation = "High irrigation requirement"

    return jsonify({
        "plant":                   plant_result,
        "soil":                    soil_result,
        "weighted_plant_kc":       round(weighted_kc,        3),
        "weighted_soil_retention": round(weighted_ret,       3),
        "irrigation_index":        round(irrigation_index,   3),
        "recommendation":          recommendation
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)