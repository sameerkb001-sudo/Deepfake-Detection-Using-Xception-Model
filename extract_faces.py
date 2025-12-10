import os
import cv2
from mtcnn import MTCNN

detector = MTCNN()
image_size = (256, 256)

splits = ["train", "test", "val"]
base_path = "./dataset"

for split in splits:
    for label in ["real", "fake"]:
        video_folder = os.path.join(base_path, split, label)
        save_folder = os.path.join(base_path, split, label)
        os.makedirs(save_folder, exist_ok=True)

        for filename in os.listdir(video_folder):
            if not filename.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                continue

            video_path = os.path.join(video_folder, filename)
            cap = cv2.VideoCapture(video_path)
            frame_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = detector.detect_faces(frame)
                for res in results:
                    x, y, w, h = res["box"]
                    face = frame[y:y+h, x:x+w]
                    face = cv2.resize(face, image_size)
                    save_path = os.path.join(save_folder, f"{filename}_{frame_count}.jpg")
                    cv2.imwrite(save_path, face)
                    frame_count += 1

            cap.release()
            print(f"Processed {filename}, saved {frame_count} faces.")
