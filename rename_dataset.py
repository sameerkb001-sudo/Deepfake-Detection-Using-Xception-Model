import os

base = "./dataset"
splits = ["train", "test", "val"]

for split in splits:
    for label_name, label_num in [("real", 0), ("fake", 1)]:
        folder = os.path.join(base, split, label_name)
        if not os.path.exists(folder): 
            continue
        for i, fname in enumerate(os.listdir(folder)):
            old = os.path.join(folder, fname)
            if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
                continue
            new = os.path.join(folder, f"{label_num}_{i}.jpg")
            os.rename(old, new)
        print(f"Renamed files in {folder}")
