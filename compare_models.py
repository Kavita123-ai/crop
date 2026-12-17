import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

val_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/validation", image_size=(128, 128), batch_size=32, shuffle=False)
y_true = np.concatenate([labels.numpy() for _, labels in val_data])

for path in ["models/crop_disease_model_15.keras",
             "models/crop_disease_model_v2.keras"]:
    model = tf.keras.models.load_model(path)
    y_pred = np.argmax(model.predict(val_data, verbose=0), axis=1)
    print(path)
    print(f"  Accuracy: {accuracy_score(y_true, y_pred) * 100:.2f}%")
    print(f"  Macro F1: {f1_score(y_true, y_pred, average='macro') * 100:.2f}%")