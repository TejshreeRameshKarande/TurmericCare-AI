
import os
import shutil
import random
from pathlib import Path

SOURCE_DIR = Path("ml/data/raw/Turmeric Plant Disease")
OUTPUT_DIR = Path("ml/data/processed")

random.seed(42)

SPLITS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Exact duplicate detected earlier
DUPLICATE_FILE = "Rhizome Disease Root00089.JPG"

for split in SPLITS:
    for class_dir in SOURCE_DIR.iterdir():
        if class_dir.is_dir():
            (OUTPUT_DIR / split / class_dir.name).mkdir(
                parents=True, exist_ok=True
            )

for class_dir in SOURCE_DIR.iterdir():
    if not class_dir.is_dir():
        continue

    images = [
        p for p in class_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in VALID_EXTENSIONS
        and p.name != DUPLICATE_FILE
    ]

    random.shuffle(images)

    total = len(images)
    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    split_images = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in split_images.items():
        for image_path in files:
            destination = (
                OUTPUT_DIR / split / class_dir.name / image_path.name
            )
            shutil.copy2(image_path, destination)

    print(f"\n{class_dir.name}")
    for split, files in split_images.items():
        print(f"{split}: {len(files)}")

print("\nDataset splitting completed!")
