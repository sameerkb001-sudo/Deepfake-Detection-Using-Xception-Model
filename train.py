import os
import torch
import torch.optim as optim
from torchvision import transforms

from my_dataset import MyDataSet
from utils import set_random_seed, read_data, train_loop, get_logger


# ----------------- Model Selection -----------------
from models.alexnet import AlexNet
from models.googlenet import GoogLeNet
from models.resnet import resnet101
from models.resnext import resnext101_32x8d as resnext101
from models.densenet import densenet201
from models.swintransformer import swin_small
from models.mobilenet import MobileNetV2
from models.mobilevit import mobile_vit_small as mit
from models.regnet import create_regnet
from models.convnext import convnext_small
from models.efficientnet import efficientnet_b2 as efficientnet
from models.efficientnetv2 import efficientnetv2_m as efficientnetv2
from models.xception import xception
from models.shufflenet import shufflenet_v2_x2_0 as shufflenet
from models.visiontransformer import vit_base_patch16_256_in21k as vit
from models.vgg import vgg19_bn as vgg


def create_model(model_name: str, device, num_classes: int):
    model_dict = {
        "alexnet": AlexNet,
        "googlenet": GoogLeNet,
        "resnet": resnet101,
        "resnext": resnext101,
        "densenet": densenet201,
        "swint": swin_small,
        "mobilenet": MobileNetV2,
        "mit": mit,
        "regnet": create_regnet,
        "convnext": convnext_small,
        "efficientnet": efficientnet,
        "ev2": efficientnetv2,
        "xception": xception,
        "shufflenet": shufflenet,
        "vit": vit,
        "vgg": vgg,
    }
    if model_name not in model_dict:
        raise ValueError(f"Unsupported model: {model_name}")
    return model_dict[model_name](num_classes=num_classes).to(device)


# ----------------- Training Runner -----------------
def run(args):
    set_random_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Using", device)

    train_paths, train_labels, test_paths, test_labels, val_paths, val_labels = read_data(args.data_path)

    data_transform = {
        "train": transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        "test": transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }

    train_dataset = MyDataSet(train_paths, train_labels, transform=data_transform["train"])
    test_dataset = MyDataSet(test_paths, test_labels, transform=data_transform["test"])
    val_dataset = MyDataSet(val_paths, val_labels, transform=data_transform["test"])

    batch_size = args.batch_size
    num_workers = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    print(f"Using {num_workers} dataloader workers")

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                               pin_memory=True, num_workers=num_workers,
                                               collate_fn=train_dataset.collate_fn)

    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                                              pin_memory=True, num_workers=num_workers,
                                              collate_fn=test_dataset.collate_fn)

    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                             pin_memory=True, num_workers=num_workers,
                                             collate_fn=val_dataset.collate_fn)

    model = create_model(args.model, device, args.num_classes)
    print("Using model:", args.model)

    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=5e-2)

    best_acc = 0.0
    logger = get_logger(args.model)
    logger.info("Training started")

    # ---------------------- TRAINING LOOP ----------------------
    for epoch in range(args.epochs):
        print(f"\n----- Epoch {epoch + 1}/{args.epochs} -----")
        test_acc, _, _ = train_loop(
            model=model,
            optimizer=optimizer,
            train_loader=train_loader,
            test_loader=test_loader,
            val_loader=val_loader,
            device=device,
            epoch=epoch,
            logger=logger,
        )

        if test_acc > best_acc:
            best_acc = test_acc
            os.makedirs("./save", exist_ok=True)
            torch.save(model.state_dict(), f"./save/best_{args.model}_model.pth")
            logger.info("🔥 Best model saved")

    # ---------------------- FINAL TESTING AFTER TRAINING ----------------------
    print("\nTraining completed. Loading best model for final testing...")

    best_model_path = f"./save/best_{args.model}_model.pth"
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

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

    print("Final Test Accuracy:", correct / total)



# ----------------- Main -----------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="./dataset")
    parser.add_argument("--model", type=str, default="xception")
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    run(args)
