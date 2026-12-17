import numpy as np
import tensorflow as tf

from uncertainty import IMG_SIZE, _forward

PASSES = 20

val_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/validation", image_size=IMG_SIZE, batch_size=32, shuffle=False)

all_probs, all_labels = [], []
for images, labels in val_data:
    probs = np.mean(
        [_forward(images, mc_dropout=True).numpy() for _ in range(PASSES)], axis=0)
    all_probs.append(probs)
    all_labels.append(labels.numpy())

probs = np.concatenate(all_probs)
labels = np.concatenate(all_labels)

confidence = probs.max(axis=1)
correct = probs.argmax(axis=1) == labels
entropy = -np.sum(probs * np.log(probs + 1e-10), axis=1)
uncertainty = entropy / np.log(probs.shape[1]) * 100

print(f"Validation accuracy: {correct.mean() * 100:.2f}%")

# Calibration error: gap between confidence and real accuracy
ece = 0.0
edges = np.linspace(0, 1, 11)
for low, high in zip(edges[:-1], edges[1:]):
    group = (confidence > low) & (confidence <= high)
    if group.any():
        ece += group.mean() * abs(correct[group].mean() - confidence[group].mean())
print(f"Calibration error (ECE): {ece * 100:.2f}%\n")

print("Threshold | Warned | Accuracy without warning | Errors caught")
for t in [5, 10, 15, 20, 25, 30, 35, 40]:
    warned = uncertainty > t
    accepted = correct[~warned].mean() * 100 if (~warned).any() else 0
    caught = (warned & ~correct).sum() / max((~correct).sum(), 1) * 100
    print(f"{t:9} | {warned.mean() * 100:5.1f}% | {accepted:23.2f}% | {caught:12.1f}%")