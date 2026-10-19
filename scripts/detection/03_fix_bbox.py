from pathlib import Path
from copy import deepcopy
from common import load, save, verify

for number in (1, 2):
    folder = Path(f"data/dataset_{number}_coconut/train")
    input_path = folder / "_annotations.coco.json"
    output_path = folder / "_annotations.cleaned.json"

    data = deepcopy(load(input_path))

    image_lookup = {
        im["id"]: im
        for im in data["images"]
    }

    cleaned = []
    fixed_count = 0
    removed_count = 0

    for ann in data["annotations"]:
        img = image_lookup[ann["image_id"]]

        x, y, w, h = ann["bbox"]

        if w <= 0 or h <= 0:
            removed_count += 1
            continue

        img_w = img["width"]
        img_h = img["height"]

        x1 = max(0, min(x, img_w))
        y1 = max(0, min(y, img_h))
        x2 = max(0, min(x + w, img_w))
        y2 = max(0, min(y + h, img_h))

        new_w = x2 - x1
        new_h = y2 - y1

        if new_w <= 0 or new_h <= 0:
            removed_count += 1
            continue

        new_bbox = [x1, y1, new_w, new_h]

        if any(abs(a - b) > 1e-6 for a, b in zip(ann["bbox"], new_bbox)):
            fixed_count += 1

        ann["bbox"] = new_bbox
        ann["area"] = new_w * new_h

        cleaned.append(ann)

    data["annotations"] = cleaned

    save(output_path, data)

    issues = verify(data, folder)

    print(f"\nDATASET {number}")
    print(f"Fixed: {fixed_count}")
    print(f"Removed: {removed_count}")
    print(f"Remaining annotations: {len(cleaned)}")
    print(f"Remaining issues: {len(issues)}")
    print(f"Saved: {output_path}")