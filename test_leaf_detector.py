
import tensorflow as tf
from pathlib import Path

IMG_SIZE = (128, 128)

# Load trained model
model = tf.keras.models.load_model(
    "models/leaf_detector.keras"
)

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/leaf_binary/test",
    image_size=IMG_SIZE,
    batch_size=32,
    label_mode="binary",
    shuffle=False
)

# Evaluate model
loss, accuracy = model.evaluate(test_ds)

print("\nTest Results")
print("Test Accuracy:", round(accuracy * 100, 2), "%")
print("Test Loss:", round(loss, 4))

# Display class names
print("Class names:", test_ds.class_names)
