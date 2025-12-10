import os
import sys
import random
import logging

import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


# -------------------------------------------------
# Set random seed
# -------------------------------------------------
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------------------------------
# Read dataset (train / test / val)
# Expect folder format:
# dataset/train/real  , dataset/train/fake
# dataset/test/real   , dataset/test/fake
# dataset/val/real    , dataset/val/fake
# -------------------------------------------------
def read_data(root: str):
    train_folder = os.path.join(root, "train")
    test_folder  = os.path.join(root, "test")
    val_folder   = os.path.join(root, "val")

    supported = [".jpg", ".jpeg", ".png"]

    def load_images(folder):
        images, labels = [], []
        for cls in ["real", "fake"]:
            cls_folder = os.path.join(folder, cls)
            label = 0 if cls == "real" else 1
            for img in os.listdir(cls_folder):
                if os.path.splitext(img)[-1].lower() in supported:
                    images.append(os.path.join(cls_folder, img))
                    labels.append(label)
        return images, labels

    train_paths, train_labels = load_images(train_folder)
    test_paths,  test_labels  = load_images(test_folder)
    val_paths,   val_labels   = load_images(val_folder)

    print(f"Train: {len(train_paths)}")
    print(f"Test : {len(test_paths)}")
    print(f"Val  : {len(val_paths)}")

    return train_paths, train_labels, test_paths, test_labels, val_paths, val_labels


# -------------------------------------------------
# Train loop (single epoch)
# -------------------------------------------------
def train(model, optimizer, data_loader, device, epoch):
    model.train()
    loss_function = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    accu_loss = torch.zeros(1).to(device)
    accu_num = torch.zeros(1).to(device)
    optimizer.zero_grad()

    sample_num = 0
    data_loader = tqdm(data_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        images, labels = data
        sample_num += images.shape[0]

        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]
        accu_num += torch.eq(pred_classes, labels.to(device)).sum()

        loss = loss_function(pred, labels.to(device))
        loss.backward()
        accu_loss += loss.detach()

        train_loss = accu_loss.item() / (step + 1)
        train_acc = accu_num.item() / sample_num

        data_loader.desc = f"[train epoch {epoch + 1}] loss: {train_loss:.3f}, acc: {train_acc:.3f}"

        if not torch.isfinite(loss):
            print("WARNING: non-finite loss, ending training", loss)
            sys.exit(1)

        optimizer.step()
        optimizer.zero_grad()

    return train_loss, train_acc


# -------------------------------------------------
# Evaluation function (for test & val)
# -------------------------------------------------
@torch.no_grad()
def evaluate(model, data_loader, device, epoch, mode="test"):
    loss_function = torch.nn.CrossEntropyLoss()

    model.eval()
    accu_num = torch.zeros(1).to(device)
    accu_loss = torch.zeros(1).to(device)
    sample_num = 0
    data_loader = tqdm(data_loader, file=sys.stdout)

    all_labels = []
    all_preds = []
    all_probs = []

    for step, data in enumerate(data_loader):
        images, labels = data
        sample_num += images.shape[0]
        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]
        accu_num += torch.eq(pred_classes, labels.to(device)).sum()

        loss = loss_function(pred, labels.to(device))
        accu_loss += loss

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(pred_classes.cpu().numpy())
        all_probs.extend(torch.softmax(pred, dim=1).cpu().numpy())

        acc = accu_num.item() / sample_num
        data_loader.desc = f"[{mode} epoch {epoch + 1}] loss: {accu_loss.item() / (step + 1):.3f}, acc: {acc:.3f}"

    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, np.array(all_probs)[:, 1])

    return (accu_loss.item() / (step + 1),
            acc,
            precision, recall, f1, auc,
            all_labels, all_preds)


# -------------------------------------------------
# Logger
# -------------------------------------------------
def get_logger(model_name: str):
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(message)s")

    file_handler = logging.FileHandler(f"./logs/{model_name}.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


# -------------------------------------------------
# Train + Validate for entire epoch
# -------------------------------------------------
def train_loop(model, optimizer, train_loader, test_loader, val_loader, device, epoch, logger):
    train_loss, train_acc = train(model, optimizer, train_loader, device, epoch)

    test_loss, test_acc, *_ = evaluate(model, test_loader, device, epoch, mode="TEST")
    val_loss, val_acc, precision, recall, f1, auc, all_labels, all_preds = evaluate(model, val_loader, device, epoch, mode="VAL")

    if logger:
        logger.info(
            f"Epoch: {epoch + 1}, "
            f"Train Loss: {train_loss:.3f}, Train Acc: {train_acc:.3f}, "
            f"Test Loss: {test_loss:.3f}, Test Acc: {test_acc:.3f}, "
            f"Val Loss: {val_loss:.3f}, Val Acc: {val_acc:.3f}, "
            f"Precision: {precision:.3f}, Recall: {recall:.3f}, "
            f"F1: {f1:.3f}, AUC: {auc:.3f}"
        )

    return val_acc, all_labels, all_preds
