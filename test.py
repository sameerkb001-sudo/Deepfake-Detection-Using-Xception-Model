import os
import torch
from torchvision import transforms
from my_dataset import MyDataSet
from utils import read_data
from train import create_model   # reuse model creation function


# ----------------- SETTINGS -----------------
DATA_PATH = "./dataset"
MODEL_NAME = "xception"          # change if you trained a different model
NUM_CLASSES = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = f"./save/best_{MODEL_NAME}_model.pth"


def main():
    device = torch.device(DEVICE)
    print("Using", device)

    # Load dataset paths
    _, _, test_paths, test_labels, _, _ = read_data(DATA_PATH)

    # Transform (same as train.py)
    data_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Dataset + Loader
    test_dataset = MyDataSet(test_paths, test_labels, transform=data_transform)
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        pin_memory=True,
        num_workers=4,
        collate_fn=test_dataset.collate_fn
    )

    # Load model
    model = create_model(MODEL_NAME, device, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    print("\nLoaded best model — testing on test dataset...\n")

    # Evaluate
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"Final Test Accuracy: {correct / total:.4f}")


if __name__ == "__main__":
    main()
