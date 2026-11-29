from pathlib import Path
from shutil import copy2
from collections import defaultdict
from common import load

# Thư mục gốc project
BASE_DIR = Path(__file__).resolve().parent.parent

# Nguồn dữ liệu COCO
SOURCES = {
    "train": BASE_DIR / "output" / "augmented" / "train",
    "val": BASE_DIR / "output" / "split" / "val",
    "test": BASE_DIR / "output" / "split" / "test",
}

# Thư mục xuất YOLO
YOLO_DIR = BASE_DIR / "output" / "yolo"


def coco_to_yolo(bbox, img_width, img_height):
    """Chuyển bbox COCO sang YOLO normalized."""

    x, y, w, h = bbox

    x_center = (x + w / 2) / img_width
    y_center = (y + h / 2) / img_height
    width = w / img_width
    height = h / img_height

    return x_center, y_center, width, height


total_images = 0
total_boxes = 0

for split, folder in SOURCES.items():

    print(f"\n========== {split.upper()} ==========")

    # Đọc COCO JSON 1 class
    data = load(folder / "annotations_1class.json")

    images_dst = YOLO_DIR / "images" / split
    labels_dst = YOLO_DIR / "labels" / split

    images_dst.mkdir(parents=True, exist_ok=True)
    labels_dst.mkdir(parents=True, exist_ok=True)

    # Nhóm annotation theo image_id
    anns_by_image = defaultdict(list)

    for ann in data["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    split_boxes = 0

    for im in data["images"]:

        image_id = im["id"]
        filename = Path(im["file_name"]).name

        img_width = im["width"]
        img_height = im["height"]

        if img_width <= 0 or img_height <= 0:
            raise ValueError(f"Invalid image size: {filename}")

        # Copy ảnh
        source_image = folder / "images" / im["file_name"]
        target_image = images_dst / filename

        if not source_image.is_file():
            raise FileNotFoundError(source_image)

        copy2(source_image, target_image)

        # Tạo file label tương ứng
        label_path = labels_dst / f"{Path(filename).stem}.txt"

        lines = []

        for ann in anns_by_image[image_id]:

            if ann["category_id"] != 1:
                raise ValueError(
                    f"Unexpected category: {ann['category_id']}"
                )

            values = coco_to_yolo(
                ann["bbox"],
                img_width,
                img_height
            )

            if not all(0 <= value <= 1 for value in values):
                raise ValueError(
                    f"Invalid YOLO bbox in {filename}: {values}"
                )

            # YOLO class ID = 0
            line = "0 " + " ".join(
                f"{value:.8f}" for value in values
            )

            lines.append(line)
            split_boxes += 1

        # Ảnh không có đối tượng sẽ có file txt rỗng
        label_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8"
        )

    print(f"Images: {len(data['images'])}")
    print(f"Labels: {len(data['images'])}")
    print(f"Boxes: {split_boxes}")

    total_images += len(data["images"])
    total_boxes += split_boxes

# Tạo data.yaml cho YOLOv5s và YOLOv8
yaml_path = YOLO_DIR / "data.yaml"

yaml_content = (
    f"path: '{YOLO_DIR.as_posix()}'\n"
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n"
    "nc: 1\n"
    "names: ['coconut']\n"
)

yaml_path.write_text(yaml_content, encoding="utf-8")

print("\n========== YOLO EXPORT COMPLETED ==========")
print(f"Total images: {total_images}")
print(f"Total boxes: {total_boxes}")
print(f"Saved to: {YOLO_DIR}")
print(f"YAML: {yaml_path}")