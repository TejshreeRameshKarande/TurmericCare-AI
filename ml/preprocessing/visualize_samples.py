
import os
import random
import matplotlib.pyplot as plt
from PIL import Image

DATASET_PATH = "ml/data/raw/Turmeric Plant Disease"

random.seed(42)

classes = sorted(os.listdir(DATASET_PATH))

fig, axes = plt.subplots(
    nrows=len(classes),
    ncols=3,
    figsize=(12, 16)
)

for row, class_name in enumerate(classes):

    class_path = os.path.join(DATASET_PATH, class_name)

    images = [
        f for f in os.listdir(class_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    selected_images = random.sample(images, min(3, len(images)))

    for col, filename in enumerate(selected_images):

        image_path = os.path.join(class_path, filename)

        img = Image.open(image_path)

        axes[row, col].imshow(img)
        axes[row, col].set_title(class_name)
        axes[row, col].axis("off")

plt.tight_layout()
plt.show()
