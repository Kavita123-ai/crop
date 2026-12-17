
import tensorflow as tf
from pathlib import Path
from PIL import Image

# Download CIFAR-10 dataset automatically
(train_images, train_labels), _ = tf.keras.datasets.cifar10.load_data()

# All CIFAR-10 classes are non-leaf categories
output_dir = Path("dataset/not_leaf")
output_dir.mkdir(parents=True, exist_ok=True)

count = 0

for image in train_images:
    if count >= 1000:
        break

    filename = output_dir / f"cifar_nonleaf_{count}.jpg"

    if not filename.exists():
        Image.fromarray(image).save(filename)
        count += 1

print(f"Added {count} new non-leaf images.")
print("Images saved in dataset/not_leaf")
