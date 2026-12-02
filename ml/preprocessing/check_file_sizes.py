
import os

DATASET_PATH = "ml/data/raw/Turmeric Plant Disease"

total_size = 0

print("===== DATASET SIZE REPORT =====")

for class_name in os.listdir(DATASET_PATH):
    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    class_size = 0
    count = 0

    for filename in os.listdir(class_path):
        path = os.path.join(class_path, filename)

        if os.path.isfile(path):
            class_size += os.path.getsize(path)
            count += 1

    total_size += class_size

    print(
        f"{class_name}: {count} images | "
        f"{class_size / (1024 * 1024):.2f} MB"
    )

print("\nTotal Dataset Size:", round(total_size / (1024 * 1024), 2), "MB")
