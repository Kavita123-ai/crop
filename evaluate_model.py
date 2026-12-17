from pathlib import Path
from xml.parsers.expat import model

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Settings (same as train_model.py)
train_dir = Path("dataset/train")
test_dir = Path("dataset/test")
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# Check that train and test have the same class folders
train_classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
test_classes = sorted(p.name for p in test_dir.iterdir() if p.is_dir())

if train_classes != test_classes:
    print("Only in train:", set(train_classes) - set(test_classes))
    print("Only in test:", set(test_classes) - set(train_classes))
    raise SystemExit("Class folders do not match. Fix this first.")

# Load test data (shuffle=False keeps labels and predictions in order)
test_data = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)
class_names = test_data.class_names

# Load the existing model (it already rescales images itself)
model = tf.keras.models.load_model("models/crop_disease_model_15.keras")

# Predict
y_true = np.concatenate([labels.numpy() for _, labels in test_data])
y_pred = np.argmax(model.predict(test_data), axis=1)

# Results
labels = list(range(len(class_names)))
accuracy = accuracy_score(y_true, y_pred)
report = classification_report(
    y_true, y_pred,
    labels=labels,
    target_names=class_names,
    digits=4,
    zero_division=0,
)
summary = f"Test accuracy: {accuracy * 100:.2f}%\n\n{report}"
print(summary)

# Save the report
Path("results").mkdir(exist_ok=True)
Path("results/classification_report.txt").write_text(summary, encoding="utf-8")

# Save the confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=labels)
size = max(8, len(class_names) * 0.6)
fig, ax = plt.subplots(figsize=(size, size))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
    ax=ax, cmap="Blues", xticks_rotation=90, colorbar=False
)
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=200)

print("Saved files in the results folder.")