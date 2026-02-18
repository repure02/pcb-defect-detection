import os
import json
from typing import List, Dict, Any

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision.transforms import functional as F

DATA_DIR = "data"

# Map dataset COCO category IDs -> contiguous labels for the model
# background = 0
# copper=1, mousebite=2, open=3, pin-hole=4, short=5, spur=6
COCO_ID_TO_LABEL = {
    1: 1,  # copper
    2: 2,  # mousebite
    3: 3,  # open
    4: 4,  # pin-hole
    5: 5,  # short
    6: 6,  # spur
}

LABEL_TO_NAME = {
    1: "copper",
    2: "mousebite",
    3: "open",
    4: "pin-hole",
    5: "short",
    6: "spur",
}


class CocoDetectionDataset(Dataset):
    def __init__(self, split: str, resize_max: int | None = None):
        self.split = split
        self.split_dir = os.path.join(DATA_DIR, split)
        self.ann_path = os.path.join(self.split_dir, "_annotations.coco.json")
        self.resize_max = resize_max

        with open(self.ann_path, "r") as f:
            coco = json.load(f)

        self.images = coco["images"]
        self.annotations = coco["annotations"]

        # Group annotations by image_id for faster lookup
        self.ann_by_image_id: Dict[int, List[Dict[str, Any]]] = {}
        for a in self.annotations:
            self.ann_by_image_id.setdefault(a["image_id"], []).append(a)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx: int):
        img_info = self.images[idx]
        img_id = img_info["id"]
        file_name = img_info["file_name"]
        img_path = os.path.join(self.split_dir, file_name)

        image = Image.open(img_path).convert("RGB")

        orig_w, orig_h = image.size
        scale_x = 1.0
        scale_y = 1.0

        # Optional resize for faster training/inference
        if self.resize_max is not None:
            scale = self.resize_max / max(orig_w, orig_h)
            new_w, new_h = int(orig_w * scale), int(orig_h * scale)
            image = image.resize((new_w, new_h))

            scale_x = new_w / orig_w
            scale_y = new_h / orig_h

        image_tensor = F.to_tensor(image)

        anns = self.ann_by_image_id.get(img_id, [])

        boxes = []
        labels = []

        for a in anns:
            coco_cat = a["category_id"]
            if coco_cat not in COCO_ID_TO_LABEL:
                continue

            x, y, w, h = a["bbox"]

            # ✅ SCALE THE BOUNDING BOX
            x *= scale_x
            y *= scale_y
            w *= scale_x
            h *= scale_y

            x1, y1, x2, y2 = x, y, x + w, y + h

            if w <= 1 or h <= 1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(COCO_ID_TO_LABEL[coco_cat])

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([img_id]),
        }

        return image_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))
