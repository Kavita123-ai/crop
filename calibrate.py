import json

import numpy as np
import tensorflow as tf

from uncertainty import IMG_SIZE, _forward

PASSES = 20

val_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/validation", image_size=IMG_SIZE, batch_size=32, shuffle=False)

all_probs, all_labels = [], []
for images, labels in val_data:
    all_probs.append(np.mean(
        [_forward(images, mc_dropout=True).numpy() for _ in range(PASSES)], axis=0))
    all_labels.append(labels.numpy())
probs = np.concatenate(all_probs)
labels = np.concatenate(all_labels)


def scale(p, t):
    z = np.log(p + 1e-10) / t
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(p):
    return -np.mean(np.log(p[np.arange(len(labels)), labels] + 1e-10))


def ece(p):
    conf, correct = p.max(axis=1), p.argmax(axis=1) == labels
    total = 0.0
    for low in np.arange(0, 1, 0.1):
        group = (conf > low) & (conf <= low + 0.1 + 1e-9)
        if group.any():
            total += group.mean() * abs(correct[group].mean() - conf[group].mean())
    return total * 100


temperature = float(min(np.arange(0.3, 5.01, 0.01), key=lambda t: nll(scale(probs, t))))
calibrated = scale(probs, temperature)

print(f"Temperature: {temperature:.2f}")
print(f"ECE before : {ece(probs):.2f}%")
print(f"ECE after  : {ece(calibrated):.2f}%\n")

with open("models/calibration.json", "w") as f:
    json.dump({"temperature": temperature}, f)

correct = calibrated.argmax(axis=1) == labels
entropy = -np.sum(calibrated * np.log(calibrated + 1e-10), axis=1)
uncertainty = entropy / np.log(calibrated.shape[1]) * 100

print("Threshold | Warned | Accuracy without warning | Errors caught")
for t in [5, 10, 15, 20, 25, 30, 35, 40]:
    warned = uncertainty > t
    accepted = correct[~warned].mean() * 100 if (~warned).any() else 0
    caught = (warned & ~correct).sum() / max((~correct).sum(), 1) * 100
    print(f"{t:9} | {warned.mean() * 100:5.1f}% | {accepted:23.2f}% | {caught:12.1f}%")