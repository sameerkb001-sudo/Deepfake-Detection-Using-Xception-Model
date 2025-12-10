import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from PIL import Image
import io
import torchvision.transforms as transforms
from model_architecture import DeepfakeModel

# Load model
model = DeepfakeModel(num_classes=2)
state_dict = torch.load("models/xception.pth", map_location="cpu")
model.load_state_dict(state_dict, strict=False)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def detect_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(img_tensor)
        confidence = torch.softmax(output, dim=1)[0]
        pred = confidence.argmax().item()

    return ("REAL" if pred == 0 else "FAKE", float(confidence[pred]))
