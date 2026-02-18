import os
import json
import torch
import numpy as np
from collections import defaultdict
from PIL import Image
from torchvision.transforms import functional as F
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from dataset import LABEL_TO_NAME

DATA_DIR = "data"
MODEL_PATH = "models/fasterrcnn_pcb.pt"
SPLIT = "test"
THRESH = 0.7


def get_model(num_classes: int):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    ckpt = torch.load(MODEL_PATH, map_location=device)
    model = get_model(num_classes=1 + 6)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    split_dir = os.path.join(DATA_DIR, SPLIT)
    ann_path = os.path.join(split_dir, "_annotations.coco.json")

    with open(ann_path, "r") as f:
        coco = json.load(f)

    file_names = [img["file_name"] for img in coco["images"]]

    counts = defaultdict(int)
    scores_per_class = defaultdict(list)
    total_preds = 0

    with torch.no_grad():
        for fn in file_names:
            img_path = os.path.join(split_dir, fn)
            img = Image.open(img_path).convert("RGB")

            w, h = img.size
            scale = 512 / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)))

            x = F.to_tensor(img).to(device)
            preds = model([x])[0]

            boxes = preds["boxes"].cpu().numpy()
            labels = preds["labels"].cpu().numpy()
            scores = preds["scores"].cpu().numpy()

            for lab, sc in zip(labels, scores):
                if sc >= THRESH:
                    class_name = LABEL_TO_NAME[int(lab)]
                    counts[class_name] += 1
                    scores_per_class[class_name].append(float(sc))
                    total_preds += 1

    print("\n=== Evaluation (Threshold = 0.7) ===")
    print(f"Total predictions: {total_preds}")

    for cls in LABEL_TO_NAME.values():
        cls_count = counts[cls]
        if cls_count > 0:
            avg_score = np.mean(scores_per_class[cls])
            print(f"{cls:12s} | detections: {cls_count:4d} | avg_conf: {avg_score:.3f}")
        else:
            print(f"{cls:12s} | detections:    0 | avg_conf: -")


if __name__ == "__main__":
    main()
