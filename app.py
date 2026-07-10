from flask import Flask, render_template, request, jsonify
import numpy as np
from PIL import Image
import base64
import io
import re
import joblib

app = Flask(__name__)
model = joblib.load("digit_model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    image_data = data["image"]

    image_data = re.sub("^data:image/.+;base64,", "", image_data)
    image_bytes = base64.b64decode(image_data)

    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    img_array = np.array(img)

    # Find the bounding box of the drawn (white) pixels
    coords = np.column_stack(np.where(img_array > 20))
    if coords.size == 0:
        return jsonify({"digit": -1, "confidence": 0.0})

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    # Add padding around the digit
    pad = 20
    y_min = max(0, y_min - pad)
    x_min = max(0, x_min - pad)
    y_max = min(img_array.shape[0], y_max + pad)
    x_max = min(img_array.shape[1], x_max + pad)

    cropped = img.crop((x_min, y_min, x_max, y_max))

    # Resize to 8x8 using high-quality downsampling
    small = cropped.resize((8, 8), Image.LANCZOS)
    small_array = np.array(small).astype("float64")

    # Scale to match training data range (0-16)
    small_array = (small_array / 255.0) * 16

    img_flat = small_array.flatten().reshape(1, -1)
    img_scaled = scaler.transform(img_flat)

    prediction = model.predict(img_scaled)[0]
    probabilities = model.predict_proba(img_scaled)[0]
    confidence = float(probabilities[prediction])

    return jsonify({
        "digit": int(prediction),
        "confidence": confidence
    })


if __name__ == "__main__":
    app.run(debug=True)