
from PIL import Image
import matplotlib.pyplot as plt

path1 = "ml/data/raw/Turmeric Plant Disease/Rhizome Disease Root/Rhizome Disease Root00088.JPG"

path2 = "ml/data/raw/Turmeric Plant Disease/Rhizome Disease Root/Rhizome Disease Root00089.JPG"

img1 = Image.open(path1)
img2 = Image.open(path2)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img1)
plt.title("Image 00088")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img2)
plt.title("Image 00089")
plt.axis("off")

plt.tight_layout()
plt.show()
