from pathlib import Path
from collections import defaultdict
from math import isclose
from common import load, verify

BASE = Path(__file__).resolve().parent.parent
YOLO = BASE / "output" / "yolo"

SOURCES = {
    "train": BASE / "output" / "augmented" / "train",
    "val": BASE / "output" / "split" / "val",
    "test": BASE / "output" / "split" / "test",
}

total_images = 0
total_boxes = 0
all_errors = []

for split, folder in SOURCES.items():
    data = load(folder / "annotations_1class.json")

    errors = verify(data, folder / "images")

    anns_by_image = defaultdict(list)
    for ann in data["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    stems = set()
    split_boxes = 0

    for im in data["images"]:
        name = Path(im["file_name"]).name
        stem = Path(name).stem

        if stem in stems:
            errors.append(f"Duplicate image stem: {stem}")
        stems.add(stem)

        yolo_image = YOLO / "images" / split / name
        label_file = YOLO / "labels" / split / f"{stem}.txt"

        if not yolo_image.is_file():
            errors.append(f"Missing YOLO image: {name}")

        if not label_file.is_file():
            errors.append(f"Missing YOLO label: {name}")
            continue

        lines = [
            line.strip()
            for line in label_file.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        expected = anns_by_image[im["id"]]

        if len(lines) != len(expected):
            errors.append(
                f"{name}: expected {len(expected)} boxes, "
                f"found {len(lines)}"
            )
            continue

        for ann, line in zip(expected, lines):
            try:
                values = line.split()
                if len(values) != 5 or values[0] != "0":
                    raise ValueError("Invalid YOLO format")

                actual = [float(v) for v in values[1:]]

                x, y, w, h = ann["bbox"]
                iw, ih = im["width"], im["height"]

                expected_values = [
                    (x + w / 2) / iw,
                    (y + h / 2) / ih,
                    w / iw,
                    h / ih,
                ]

                if not all(
                    isclose(a, b, abs_tol=1e-6)
                    for a, b in zip(actual, expected_values)
                ):
                    errors.append(
                        f"{name}: bbox mismatch "
                        f"(annotation {ann['id']})"
                    )

            except (ValueError, ZeroDivisionError) as exc:
                errors.append(f"{name}: {exc}")

        split_boxes += len(lines)

    print(f"\n========== {split.upper()} ==========")
    print(f"Images: {len(data['images'])}")
    print(f"Verified boxes: {split_boxes}")
    print(f"Issues: {len(errors)}")

    for issue in errors[:10]:
        print(" -", issue)

    total_images += len(data["images"])
    total_boxes += split_boxes
    all_errors.extend(errors)

print("\n========== FINAL VALIDATION ==========")
print(f"Total images: {total_images}")
print(f"Total verified boxes: {total_boxes}")
print(f"Total issues: {len(all_errors)}")

if all_errors:
    raise ValueError("Final validation failed!")

print("ALL CHECKS PASSED!")