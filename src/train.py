import os
import time
import numpy as np
import random
import torch
from torch.utils.data import DataLoader

import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from dataset import CocoDetectionDataset, collate_fn, LABEL_TO_NAME

MODEL_OUT = "models/fasterrcnn_pcb.pt"

# Making the results reproducible
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

def get_model(num_classes: int):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_one_epoch(model, loader, optimizer, device, epoch: int):
    model.train()
    running = 0.0
    n = 0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        running += losses.item()
        n += 1

        if n % 20 == 0:
            print(f"Epoch {epoch} | step {n}/{len(loader)} | loss {running/n:.4f}")

    return running / max(n, 1)


def valid_loss(model, loader, device):
    model.train()  # to compute loss_dict
    with torch.no_grad():
        v_running, v_n = 0.0, 0
        for images, targets in loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            v_running += losses.item()
            v_n += 1
    return v_running / max(v_n, 1)


def main():
    os.makedirs("models", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Resize speeds things up a lot (intern-friendly)
    train_ds = CocoDetectionDataset("train", resize_max=512)
    valid_ds = CocoDetectionDataset("valid", resize_max=512)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=2, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_ds, batch_size=4, shuffle=False, num_workers=2, collate_fn=collate_fn)

    num_classes = 1 + 6  # background + 6 defects
    model = get_model(num_classes=num_classes).to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)


    epochs = 8
    best = float("inf")
    patience = 2
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        val_loss = valid_loss(model, valid_loader, device)

        dt = time.time() - t0
        print(f"\nEpoch {epoch} done in {dt:.1f}s | train_loss={train_loss:.4f} | valid_loss={val_loss:.4f}\n")

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"LR now: {current_lr}")

        # step the LR scheduler once per epoch
        scheduler.step()


        # early stopping
        if val_loss < best:
            best = val_loss
            bad_epochs = 0
            torch.save({"model_state": model.state_dict(), "label_to_name": LABEL_TO_NAME}, MODEL_OUT)
            print(f"[Saved] {MODEL_OUT} (best valid_loss={best:.4f})")
        else:
            bad_epochs += 1
            print(f"No improvement. bad_epochs={bad_epochs}/{patience}")
            if bad_epochs >= patience:
                print("Early stopping.")
                break

    print("Training complete.")


if __name__ == "__main__":
    main()
