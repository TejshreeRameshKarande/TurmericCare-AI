
import os
import hashlib
from collections import defaultdict

DATASET_PATH = "ml/data/raw/Turmeric Plant Disease"

image_hashes = defaultdict(list)

for class_name in os.listdir(DATASET_PATH):
    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    for filename in os.listdir(class_path):
        image_path = os.path.join(class_path, filename)

        with open(image_path, "rb") as file:
            file_hash = hashlib.md5(file.read()).hexdigest()

        image_hashes[file_hash].append(image_path)

duplicate_groups = {
    key: paths
    for key, paths in image_hashes.items()
    if len(paths) > 1
}

print("\n===== DUPLICATE IMAGE REPORT =====")
print("Total Images:", sum(len(v) for v in image_hashes.values()))
print("Unique Images:", len(image_hashes))
print("Duplicate Groups:", len(duplicate_groups))

for paths in duplicate_groups.values():
    print("\nDuplicate Files:")
    for path in paths:
        print(path)
