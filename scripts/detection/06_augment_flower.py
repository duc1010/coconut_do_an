from pathlib import Path
from collections import Counter, defaultdict
from copy import deepcopy
from PIL import Image
from common import load, save, verify

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "output" / "split" / "train"
DST = BASE / "output" / "augmented" / "train"
IMAGES_DST = DST / "images"

TARGET = 500
FLOWER_ID = 4

IMAGES_DST.mkdir(parents=True, exist_ok=True)

data = load(SRC / "annotations_4class.json")

images = deepcopy(data["images"])
annotations = deepcopy(data["annotations"])

anns_by_image = defaultdict(list)

for ann in data["annotations"]:
    anns_by_image[ann["image_id"]].append(ann)

flower_images = [
    im for im in data["images"]
    if any(
        a["category_id"] == FLOWER_ID
        for a in anns_by_image[im["id"]]
    )
]

flower_count = sum(
    a["category_id"] == FLOWER_ID
    for a in annotations
)

next_image_id = max(im["id"] for im in images) + 1
next_ann_id = max(a["id"] for a in annotations) + 1

# Copy ảnh gốc vào output mới
from shutil import copy2

for im in data["images"]:
    copy2(
        SRC / "images" / im["file_name"],
        IMAGES_DST / im["file_name"]
    )

# Các phép biến đổi
transforms = [
    "hflip",
    "vflip",
    "rot90",
    "rot180",
    "rot270",
    "transpose",
    "transverse"
]

def transform_bbox(bbox, width, height, mode):
    x, y, w, h = bbox

    if mode == "hflip":
        return [width - x - w, y, w, h]

    if mode == "vflip":
        return [x, height - y - h, w, h]

    if mode == "rot90":
        return [y, width - x - w, h, w]

    if mode == "rot180":
        return [width - x - w, height - y - h, w, h]

    if mode == "rot270":
        return [height - y - h, x, h, w]

    if mode == "transpose":
        return [y, x, h, w]

    if mode == "transverse":
        return [height - y - h, width - x - w, h, w]

    raise ValueError(mode)

pil_transforms = {
    "hflip": Image.Transpose.FLIP_LEFT_RIGHT,
    "vflip": Image.Transpose.FLIP_TOP_BOTTOM,
    "rot90": Image.Transpose.ROTATE_90,
    "rot180": Image.Transpose.ROTATE_180,
    "rot270": Image.Transpose.ROTATE_270,
    "transpose": Image.Transpose.TRANSPOSE,
    "transverse": Image.Transpose.TRANSVERSE
}

# Tạo ảnh augment cho tới khi đủ flower boxes
for mode in transforms:
    for im in flower_images:
        if flower_count >= TARGET:
            break

        src_image = SRC / "images" / im["file_name"]

        with Image.open(src_image) as original:
            augmented = original.transpose(
                pil_transforms[mode]
            )

            new_width, new_height = augmented.size

            new_name = (
                f"aug_{mode}_{im['id']}_"
                f"{Path(im['file_name']).stem}.png"
            )

            augmented.save(IMAGES_DST / new_name)

        new_im = deepcopy(im)
        new_im["id"] = next_image_id
        new_im["file_name"] = new_name
        new_im["width"] = new_width
        new_im["height"] = new_height

        images.append(new_im)

        for ann in anns_by_image[im["id"]]:
            new_ann = deepcopy(ann)

            new_ann["id"] = next_ann_id
            new_ann["image_id"] = next_image_id

            new_bbox = transform_bbox(
                ann["bbox"],
                im["width"],
                im["height"],
                mode
            )

            # Giới hạn sai số số thực trong ảnh
            x, y, w, h = new_bbox
            x1 = max(0, min(x, new_width))
            y1 = max(0, min(y, new_height))
            x2 = max(0, min(x + w, new_width))
            y2 = max(0, min(y + h, new_height))

            new_ann["bbox"] = [
                x1, y1, x2 - x1, y2 - y1
            ]
            new_ann["area"] = (
                (x2 - x1) * (y2 - y1)
            )

            annotations.append(new_ann)

            if ann["category_id"] == FLOWER_ID:
                flower_count += 1

            next_ann_id += 1

        next_image_id += 1

    if flower_count >= TARGET:
        break

result = {
    "images": images,
    "annotations": annotations,
    "categories": data["categories"]
}

output_json = DST / "annotations_4class.json"
save(output_json, result)

issues = verify(result, IMAGES_DST)

print("\n========== AUGMENTATION RESULT ==========")
print(f"Original images: {len(data['images'])}")
print(f"Augmented images: {len(images) - len(data['images'])}")
print(f"Total images: {len(images)}")
print(f"Total boxes: {len(annotations)}")
print(f"Flower boxes: {flower_count}")
print(f"Validation issues: {len(issues)}")
print(f"Saved: {output_json}")

if issues:
    for issue in issues[:20]:
        print(" -", issue)
    raise ValueError("Augmented dataset failed validation")

if flower_count < TARGET:
    print("WARNING: Flower target not reached")