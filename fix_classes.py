import json
from pathlib import Path

import numpy as np
import tensorflow as tf

EXTRA = "PlantVillage"
class_names = sorted(p.name for p in Path("dataset/train").iterdir() if p.is_dir())

if EXTRA not in class_names:
    raise SystemExit("PlantVillage folder not found. The fix was already applied.")
index = class_names.index(EXTRA)

old = tf.keras.models.load_model("models/crop_disease_model.keras")
assert old.output_shape[-1] == len(class_names), "Model and folders do not match"

# Same layers as before, with a new output layer that has one class less
new = tf.keras.Sequential(
    [tf.keras.Input(shape=(128, 128, 3))]
    + old.layers[:-1]
    + [tf.keras.layers.Dense(len(class_names) - 1, activation="softmax", name="output_15")]
)

# Copy the learned weights, leaving out the PlantVillage column
weights, bias = old.layers[-1].get_weights()
new.layers[-1].set_weights(
    [np.delete(weights, index, axis=1), np.delete(bias, index)]
)

new.save("models/crop_disease_model_15.keras")
class_names.remove(EXTRA)
Path("models/class_names.json").write_text(json.dumps(class_names, indent=2))

# rmdir only removes a folder if it is empty
for split in ["train", "validation", "test"]:
    folder = Path("dataset") / split / EXTRA
    if folder.exists():
        folder.rmdir()

print("Done. Classes:", len(class_names))