
import random
import shutil
from pathlib import Path

random.seed(42)

source_dir = Path("dataset/PlantVillage")

output_dirs = {
    "train": Path("dataset/train"),
    "validation": Path("dataset/validation"),
    "test": Path("dataset/test")
}

# Check the source dataset
if not source_dir.exists():
    raise FileNotFoundError("PlantVillage folder not found!")

# Create output folders
for folder in output_dirs.values():
    folder.mkdir(parents=True, exist_ok=True)

# Split images class by class
for class_dir in source_dir.iterdir():

    if not class_dir.is_dir():
        continue

    images = [
        file for file in class_dir.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    random.shuffle(images)

    total = len(images)
    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, split_images in splits.items():
        class_output = output_dirs[split_name] / class_dir.name
        class_output.mkdir(parents=True, exist_ok=True)

        for image in split_images:
            shutil.copy2(image, class_output / image.name)

    print(f"{class_dir.name}: {total} images split")

print("\nDataset splitting completed successfully!")
