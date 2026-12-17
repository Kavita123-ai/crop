
import random
import shutil
from pathlib import Path

random.seed(42)

source_leaf = Path("dataset/PlantVillage")
source_not_leaf = Path("dataset/not_leaf")
output_dir = Path("dataset/leaf_binary")

# Remove only the previously generated binary dataset
if output_dir.exists():
    shutil.rmtree(output_dir)

classes = {
    "plant_leaf": source_leaf,
    "not_leaf": source_not_leaf
}

# Create train, validation and test folders
for split in ["train", "validation", "test"]:
    for class_name in classes:
        (output_dir / split / class_name).mkdir(
            parents=True, exist_ok=True
        )

for class_name, source_dir in classes.items():

    if not source_dir.exists():
        raise FileNotFoundError(f"Folder not found: {source_dir}")

    images = [
        file for file in source_dir.rglob("*")
        if file.is_file()
        and file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    random.shuffle(images)

    # Select equal numbers from both classes
    if class_name == "plant_leaf":
        images = images[:1051]

    total = len(images)
    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, split_images in splits.items():
        for index, image in enumerate(split_images):
            destination = (
                output_dir / split_name / class_name /
                f"{index}_{image.name}"
            )
            shutil.copy2(image, destination)

    print(f"{class_name}: {total} images prepared")

print("\nBalanced dataset preparation completed!")
