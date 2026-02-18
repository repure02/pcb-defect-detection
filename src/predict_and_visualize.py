import os
import json
import random
import torch
from PIL import Image, ImageDraw

import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F

from dataset import LABEL_TO_NAME

DATA_DIR = "data"
MODEL_PATH = "models/fasterrcnn_pcb.pt"
OUT_DIR = "outputs/preds"
SPLIT = "test"


def get_model(num_classes: int):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def load_split_images():
    split_dir = os.path.join(DATA_DIR, SPLIT)
    ann_path = os.path.join(split_dir, "_annotations.coco.json")
    with open(ann_path, "r") as f:
        coco = json.load(f)
    fns = [img["file_name"] for img in coco["images"]]
    return split_dir, fns


def draw_boxes(img_pil, boxes, labels, scores, score_thr=0.7):
    draw = ImageDraw.Draw(img_pil)

    palette = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 128, 255),
        (255, 165, 0),
        (255, 0, 255),
        (0, 0, 0),
    ]

    for i, (b, lab, sc) in enumerate(zip(boxes, labels, scores)):
        if float(sc) < score_thr:
            continue

        x1, y1, x2, y2 = [float(v) for v in b]
        name = LABEL_TO_NAME.get(int(lab), str(int(lab)))
        text = f"{name} {float(sc):.2f}"

        color = palette[i % len(palette)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)

        tx, ty = x1 + 3, y1 + 3
        text_w = 8 * len(text)
        text_h = 14
        draw.rectangle([tx - 2, ty - 2, tx + text_w + 2, ty + text_h + 2], fill=color)
        draw.text((tx, ty), text, fill=(255, 255, 255))

    return img_pil


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    ckpt = torch.load(MODEL_PATH, map_location=device)

    model = get_model(num_classes=1 + 6)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    split_dir, fns = load_split_images()
    sample_fns = random.sample(fns, k=min(8, len(fns)))

    with torch.no_grad():
        for fn in sample_fns:
            path = os.path.join(split_dir, fn)
            img = Image.open(path).convert("RGB")

            # Match training resize
            w, h = img.size
            scale = 512 / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)))

            x = F.to_tensor(img).to(device)
            preds = model([x])[0]

            boxes = preds["boxes"].cpu().numpy()
            labels = preds["labels"].cpu().numpy()
            scores = preds["scores"].cpu().numpy()

            out_img = draw_boxes(img.copy(), boxes, labels, scores, score_thr=0.7)
            out_path = os.path.join(OUT_DIR, fn.replace("/", "_"))
            out_img.save(out_path)
            print("Saved:", out_path)


if __name__ == "__main__":
    main()
