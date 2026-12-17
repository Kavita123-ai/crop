import tensorflow as tf
from tensorflow.keras import layers

IMG_SIZE = (128, 128)

train_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/train", image_size=IMG_SIZE, batch_size=32)
val_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/validation", image_size=IMG_SIZE, batch_size=32, shuffle=False)
num_classes = len(train_data.class_names)

base = tf.keras.applications.MobileNetV2(
    input_shape=(128, 128, 3), include_top=False, weights="imagenet")
base.trainable = False

inputs = tf.keras.Input(shape=(128, 128, 3))
x = layers.RandomFlip("horizontal_and_vertical")(inputs)
x = layers.RandomRotation(0.1)(x)
x = layers.RandomZoom(0.1)(x)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)  # also used later for MC Dropout
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/crop_disease_model_v2.keras",
        monitor="val_accuracy", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=3, restore_best_weights=True),
]

def train(learning_rate, epochs):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])
    model.fit(train_data, validation_data=val_data,
              epochs=epochs, callbacks=callbacks)

# Stage 1: train only the new output layers
train(1e-3, 10)

# Stage 2: fine-tune the last 30 layers slowly
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
train(1e-5, 10)

print("Best model saved to models/crop_disease_model_v2.keras")