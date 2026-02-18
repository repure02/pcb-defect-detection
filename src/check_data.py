import os

DATA_DIR = "data"

def is_image(fn: str) -> bool:
    fn = fn.lower()
    return fn.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))

def main():
    if not os.path.exists(DATA_DIR):
        print(f"[ERROR] '{DATA_DIR}' not found.")
        return

    splits = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    if not splits:
        print("[ERROR] No split folders found in data/.")
        return

    total = 0
    for sp in sorted(splits):
        sp_dir = os.path.join(DATA_DIR, sp)
        imgs = [f for f in os.listdir(sp_dir) if is_image(f)]
        print(f"{sp:10s} {len(imgs)} images")
        total += len(imgs)

    print(f"\nTotal images: {total}")

if __name__ == "__main__":
    main()
