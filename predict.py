import torch
from PIL import Image
from torchvision import transforms
import argparse

from models.xception import xception  # same model used in training


def load_model(model_path, device):
    model = xception(num_classes=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def predict(image_path, model, device):
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs).item()

    return pred, probs.cpu().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="path to image")
    parser.add_argument("--model", type=str, default="./save/best_xception_model.pth")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.model, device)

    pred, prob = predict(args.image, model, device)

    if pred == 0:
        print(f"🟢 REAL IMAGE ({prob[0][0]:.4f})")
    else:
        print(f"🔴 FAKE IMAGE ({prob[0][1]:.4f})")
