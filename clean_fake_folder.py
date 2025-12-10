from PIL import Image
import os

folder = "./dataset/train/fake"

for file in os.listdir(folder):
    path = os.path.join(folder, file)
    try:
        img = Image.open(path)
        img.verify()
    except Exception:
        print("❌ Deleted:", file)
        os.remove(path)
