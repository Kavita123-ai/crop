from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from uncertainty import predict_with_uncertainty
from utils.image_quality import check_quality

LEAF_MODEL_PATH = "models/leaf_detector.keras"
UNSUPPORTED_THRESHOLD = 35.0  # uncertainty percent

leaf_model = tf.keras.models.load_model(LEAF_MODEL_PATH)


def check_if_leaf(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((128, 128), Image.BILINEAR)
    image_array = np.expand_dims(np.array(image, dtype=np.float32), axis=0)

    # Class order: not_leaf = 0, plant_leaf = 1
    prediction = leaf_model.predict(image_array, verbose=0)[0][0]
    return prediction >= 0.5


def predict_plant_disease(image_path):
    # 1. Image quality
    problems = check_quality(image_path)
    if problems:
        return {"status": "error",
                "message": ", ".join(problems) + ". Please upload a clearer photo."}

    # 2. Leaf detection
    if not check_if_leaf(image_path):
        return {"status": "error",
                "message": "Please upload a plant leaf image."}

    # 3. Disease prediction and uncertainty
    result = predict_with_uncertainty(image_path)

    # 4. Unsupported or unclear image
    if result["uncertainty"] > UNSUPPORTED_THRESHOLD:
        return {"status": "error",
                "message": "Cannot identify this leaf. Only pepper, potato and "
                           "tomato are supported. Try a clearer photo."}

    result["status"] = "success"
    result["healthy"] = "healthy" in result["disease"].lower()
    return result


if __name__ == "__main__":
    # "Copy as path" adds quotes, so remove them
    image_path = input("Enter plant leaf image path: ").strip().strip('"')

    if not Path(image_path).is_file():
        print("Image file not found!")
    else:
        result = predict_plant_disease(image_path)

        if result["status"] == "success":
            print("\n--- Plant Disease Prediction ---")
            print("Disease    :", result["disease"])
            print("Healthy    :", "Yes" if result["healthy"] else "No")
            print("Confidence :", result["confidence"], "%")
            print("Uncertainty:", result["uncertainty"], "%")
            if result["warning"]:
                print("WARNING: The model is unsure. Please ask an expert.")
        else:
            print("\n", result["message"])