
import os
from PIL import Image
from collections import Counter

DATASET_PATH = "ml/data/raw/Turmeric Plant Disease"

mode_counts = Counter()

for class_name in os.listdir(DATASET_PATH):
    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    for filename in os.listdir(class_path):
        image_path = os.path.join(class_path, filename)

        with Image.open(image_path) as img:
            mode_counts[img.mode] += 1

print("===== IMAGE COLOR MODE REPORT =====")

for mode, count in mode_counts.items():
    print(f"{mode}: {count}")

print("Total:", sum(mode_counts.values()))
