import os
import shutil
import random

real_src = r"C:\Users\91701\OneDrive\Desktop\Real"
fake_src = r"C:\Users\91701\OneDrive\Desktop\Fake"
dst_root = r"C:\Users\91701\OneDrive\Desktop\dataset"

splits = ["train", "test", "val"]
ratios = {"train": 0.70, "test": 0.20, "val": 0.10}

for split in splits:
    os.makedirs(os.path.join(dst_root, split, "real"), exist_ok=True)
    os.makedirs(os.path.join(dst_root, split, "fake"), exist_ok=True)

def split_and_copy(src_folder, cls):
    images = [img for img in os.listdir(src_folder) if img.lower().endswith((".jpg",".jpeg",".png"))]
    random.shuffle(images)

    total = len(images)
    train_end = int(total * ratios["train"])
    test_end  = train_end + int(total * ratios["test"])

    mapping = {
        "train": images[:train_end],
        "test": images[train_end:test_end],
        "val":  images[test_end:]
    }

    for split in splits:
        dst = os.path.join(dst_root, split, cls)
        for i, img in enumerate(mapping[split]):
            src_path = os.path.join(src_folder, img)
            dst_path = os.path.join(dst, img)

            if not os.path.exists(dst_path):  # Skip already copied
                shutil.copy(src_path, dst_path)

            if i % 100 == 0:  # Show progress every 100 images
                print(f"{cls.upper()} → {split}: {i}/{len(mapping[split])}")

    print(f"✔ {cls.upper()} completed: {total} images processed")

print("\n---- Splitting Real Images ----")
split_and_copy(real_src, "real")

print("\n---- Splitting Fake Images ----")
split_and_copy(fake_src, "fake")

print("\n🎉 Dataset successfully created — no duplicates.")
print("📌 Path:", dst_root)
