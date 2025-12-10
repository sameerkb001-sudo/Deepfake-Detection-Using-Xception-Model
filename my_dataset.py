from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset


class MyDataSet(Dataset):
    def __init__(self, images_path: list, images_class: list, transform=None):
        self.images_path = images_path
        self.images_class = images_class
        self.transform = transform

    def __len__(self):
        return len(self.images_path)

    def __getitem__(self, item):
        img_path = self.images_path[item]
        label = self.images_class[item]

        # Try to open as RGB — skip corrupted files
        try:
            img = Image.open(img_path).convert("RGB")
        except UnidentifiedImageError:
            print(f"[WARNING] Corrupted file skipped: {img_path}")
            return None
        except Exception as e:
            print(f"[WARNING] Error loading {img_path}: {e}")
            return None

        if self.transform is not None:
            img = self.transform(img)

        return img, label

    @staticmethod
    def collate_fn(batch):
        # Remove None samples (corrupted images)
        batch = [b for b in batch if b is not None]

        images, labels = tuple(zip(*batch))
        images = torch.stack(images, dim=0)
        labels = torch.as_tensor(labels)
        return images, labels
