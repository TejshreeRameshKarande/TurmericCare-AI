
import os
from PIL import Image

DATASET_PATH = "ml/data/raw/Turmeric Plant Disease"

total_images = 0
valid_images = 0
corrupted_images = []

for class_name in os.listdir(DATASET_PATH):
    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    for filename in os.listdir(class_path):
        image_path = os.path.join(class_path, filename)

        total_images += 1

        try:
            with Image.open(image_path) as img:
                img.verify()

            valid_images += 1

        except Exception as e:
            corrupted_images.append(image_path)

print("\n========== IMAGE INTEGRITY REPORT ==========")
print("Total Images:", total_images)
print("Valid Images:", valid_images)
print("Corrupted Images:", len(corrupted_images))

if corrupted_images:
    print("\nCorrupted Image Files:")
    for image in corrupted_images:
        print(image)
else:
    print("\nAll images are valid!")
