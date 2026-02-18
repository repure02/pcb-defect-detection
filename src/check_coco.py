import os
import json
from collections import Counter

DATA_DIR = "data"
SPLITS = ["train", "valid", "test"]

def main():
    for split in SPLITS:
        split_dir = os.path.join(DATA_DIR, split)
        ann_path = os.path.join(split_dir, "_annotations.coco.json")

        print(f"\n=== {split.upper()} ===")
        if not os.path.exists(ann_path):
            print(f"[ERROR] Missing: {ann_path}")
            continue

        with open(ann_path, "r") as f:
            coco = json.load(f)

        images = coco.get("images", [])
        anns = coco.get("annotations", [])
        cats = coco.get("categories", [])

        cat_map = {c["id"]: c["name"] for c in cats}

        print(f"Images entries in JSON: {len(images)}")
        print(f"Annotations (bboxes)    : {len(anns)}")
        print(f"Categories             : {len(cats)}")

        if cats:
            print("Category names:")
            for c in sorted(cats, key=lambda x: x["id"]):
                print(f"  id={c['id']} name={c['name']}")

        per_cat = Counter()
        missing_files = 0

        for img in images:
            fn = img.get("file_name")
            if fn:
                img_path = os.path.join(split_dir, fn)
                if not os.path.exists(img_path):
                    missing_files += 1

        for a in anns:
            cid = a.get("category_id")
            per_cat[cat_map.get(cid, str(cid))] += 1

        if per_cat:
            print("\nBBoxes per category:")
            for k, v in per_cat.most_common():
                print(f"  {k:25s} {v}")

        print(f"\nMissing image files referenced by JSON: {missing_files}")

if __name__ == "__main__":
    main()
