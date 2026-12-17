import json
import sys

import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "models/crop_disease_model_15.keras"
CLASS_NAMES_PATH = "models/class_names.json"
CALIBRATION_PATH = "models/calibration.json"
IMG_SIZE = (128, 128)
NUM_PREDICTIONS = 20
UNCERTAINTY_THRESHOLD = 15.0  # percent, chosen on the validation set

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH) as f:
    class_names = json.load(f)

with open(CALIBRATION_PATH) as f:
    TEMPERATURE = json.load(f)["temperature"]


def _forward(x, mc_dropout):
    """Only Dropout layers are random; everything else runs normally."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if isinstance(layer, tf.keras.layers.Dropout):
            x = layer(x, training=mc_dropout)
        else:
            x = layer(x, training=False)
    return x


def _calibrate(probs):
    """Temperature scaling."""
    z = np.log(probs + 1e-10) / TEMPERATURE
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def predict_with_uncertainty(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMG_SIZE, Image.BILINEAR)
    image_array = np.array(image, dtype=np.float32)[np.newaxis]

    batch = np.repeat(image_array, NUM_PREDICTIONS, axis=0)
    predictions = _forward(batch, mc_dropout=True).numpy()
    probs = _calibrate(predictions.mean(axis=0))

    predicted_class = int(np.argmax(probs))
    entropy = -np.sum(probs * np.log(probs + 1e-10))
    uncertainty = float(entropy / np.log(len(probs)) * 100)

    return {
        "predicted_class": predicted_class,
        "disease": class_names[predicted_class],
        "confidence": round(float(probs[predicted_class]) * 100, 2),
        "uncertainty": round(uncertainty, 2),
        "warning": uncertainty > UNCERTAINTY_THRESHOLD,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python uncertainty.py <image_path>")

    result = predict_with_uncertainty(sys.argv[1])
    print("Prediction :", result["disease"])
    print("Confidence :", result["confidence"], "%")
    print("Uncertainty:", result["uncertainty"], "%")
    if result["warning"]:
        print("WARNING: The model is unsure. Upload a clearer leaf photo or ask an expert.")