import os
import requests
import time

SAVE_FOLDER = "./dataset/train/fake"
os.makedirs(SAVE_FOLDER, exist_ok=True)

TOTAL = 200  # number of fake images to download

for i in range(TOTAL):
    try:
        # Fake faces API with random seed
        url = f"https://fakeface.rest/face/random?timestamp={time.time()}"
        response = requests.get(url, timeout=10).json()

        img_url = response["image_url"]  # actual face image
        img_data = requests.get(img_url).content

        img_path = os.path.join(SAVE_FOLDER, f"1_fake_{i}.jpg")
        with open(img_path, "wb") as f:
            f.write(img_data)

        print(f"[{i+1}/{TOTAL}] Downloaded: {img_path}")

        time.sleep(0.5)   # polite delay so API does not block

    except Exception as e:
        print(f"⚠ Error at image {i}: {e}")
