from pathlib import Path
from common import load

for number in (1, 2):
    path = Path(
        f"data/dataset_{number}_coconut/train/_annotations.coco.json"
    )

    data = load(path)

    images = {
        img["id"]: img
        for img in data["images"]
    }

    print(f"\n========== DATASET {number} ==========")

    for ann in data["annotations"]:
        img = images.get(ann["image_id"])

        if img is None:
            continue

        x, y, w, h = ann["bbox"]

        img_w = img["width"]
        img_h = img["height"]

        if w <= 0 or h <= 0:
            print(
                f"Annotation {ann['id']}: INVALID BBOX "
                f"{ann['bbox']}"
            )
            continue

        left = max(0, -x)
        top = max(0, -y)
        right = max(0, x + w - img_w)
        bottom = max(0, y + h - img_h)

        if any(v > 0.001 for v in (left, top, right, bottom)):
            print(
                f"Annotation {ann['id']}: "
                f"bbox={ann['bbox']}, "
                f"image_size=({img_w}, {img_h}), "
                f"overflow=(L:{left:.2f}, T:{top:.2f}, "
                f"R:{right:.2f}, B:{bottom:.2f})"
            )