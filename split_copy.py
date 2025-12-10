import os
import shutil
import random

real_src = r"C:\Users\91701\OneDrive\Desktop\Real"
fake_src = r"C:\Users\91701\OneDrive\Desktop\Fake"
dst_root = r"C:\Deepfake_dataset"   # <-- IMPORTANT: not OneDrive

splits = ["train", "test", "val"]
ratios = {"train": 0.70, "test": 0.20, "val": 0.10}

for split in splits:
    os.makedirs(os.path.join(dst_root, split, "real"), exist_ok=True)
    os.makedirs(os.path.join(dst_root, split, "fake"), exist_ok=True)

def split_and_copy(src_folder, cls_name):
    images = [img for img in os.listdir(src_folder) if img.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(images)

    total = len(images)
    train_end = int(total * ratios["train"])
    test_end = train_end + int(total * ratios["test"])

    mapping = {
        "train": images[:train_end],
        "test": images[train_end:test_end],
        "val": images[test_end:]
    }

    for split in splits:
        for i, img in enumerate(mapping[split]):
            src = os.path.join(src_folder, img)
            dst = os.path.join(dst_root, split, cls_name, img)

            if not os.path.exists(dst):  # skip if already copied
                shutil.copy2(src, dst)   # copy2 = avoids onedrive lock

            if i % 200 == 0:
                print(f"{cls_name.upper()} → {split}: {i}/{len(mapping[split])}")

    print(f"✔ Completed {cls_name} ({total} images)")

print("\n---- Copying REAL images ----")
split_and_copy(real_src, "real")

print("\n---- Copying FAKE images ----")
split_and_copy(fake_src, "fake")

print("\n🎉 Copying finished successfully!")
print(f"📌 Dataset created at: {dst_root}")
