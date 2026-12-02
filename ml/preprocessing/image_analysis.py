
import os
from PIL import Image
from collections import Counter

DATASET_PATH = "ml/data/raw/Turmeric Plant Disease"

dimensions = Counter()
total_images = 0

for class_name in os.listdir(DATASET_PATH):
    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    for filename in os.listdir(class_path):
        image_path = os.path.join(class_path, filename)

        try:
            with Image.open(image_path) as img:
                dimensions[img.size] += 1
                total_images += 1

        except Exception as e:
            print("Error:", image_path, e)

print("\n===== IMAGE DIMENSION ANALYSIS =====")
print("Total Images:", total_images)
print("\nUnique Dimensions:", len(dimensions))

print("\nDimension Distribution:")
for size, count in dimensions.most_common():
    print(f"{size[0]} x {size[1]} : {count} images")
