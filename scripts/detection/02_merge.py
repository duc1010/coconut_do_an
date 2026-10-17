from pathlib import Path
from shutil import copy2
from common import load, save, CLASSES, verify

# Lấy thư mục gốc của project
BASE_DIR = Path(__file__).resolve().parent.parent

# Folder lưu dataset sau khi merge
out = BASE_DIR / "output" / "merged"
images_out = out / "images"
images_out.mkdir(parents=True, exist_ok=True)

# Khởi tạo COCO dataset mới
merged = {
    "images": [],
    "annotations": [],
    "categories": [
        {
            "id": i + 1,
            "name": name,
            "supercategory": "coconut"
        }
        for i, name in enumerate(CLASSES)
    ]
}

next_image_id = 1
next_ann_id = 1

# Lần lượt merge dataset 1 và dataset 2
for number in (1, 2):

    folder = (
        BASE_DIR
        / "data"
        / f"dataset_{number}_coconut"
        / "train"
    )

    # Đọc JSON đã được làm sạch
    json_path = folder / "_annotations.cleaned.json"
    data = load(json_path)

    print(f"\nProcessing Dataset {number}...")

    # Ánh xạ category ID cũ sang ID mới
    old_categories = {
        c["id"]: c["name"]
        for c in data["categories"]
    }

    category_map = {
        cid: CLASSES.index(name) + 1
        for cid, name in old_categories.items()
        if name in CLASSES
    }

    # Lưu ánh xạ image ID cũ -> image ID mới
    image_map = {}

    # Gộp ảnh
    for im in data["images"]:

        old_path = folder / im["file_name"]

        if not old_path.is_file():
            raise FileNotFoundError(
                f"Missing image: {old_path}"
            )

        # Tạo tên file duy nhất cho từng ảnh
        new_name = (
            f"d{number}_{im['id']:06d}_"
            f"{Path(im['file_name']).name}"
        )

        new_path = images_out / new_name

        # Không cho phép ghi đè file
        if new_path.exists():
            raise FileExistsError(
                f"Image already exists: {new_path}"
            )

        copy2(old_path, new_path)

        # Tạo thông tin ảnh với ID mới
        new_im = dict(im)
        new_im["id"] = next_image_id
        new_im["file_name"] = new_name

        merged["images"].append(new_im)

        image_map[im["id"]] = next_image_id
        next_image_id += 1

    # Gộp annotations
    for ann in data["annotations"]:

        old_category_id = ann["category_id"]

        if old_category_id not in category_map:
            raise ValueError(
                f"Unexpected class in Dataset {number}: "
                f"{old_categories.get(old_category_id)}"
            )

        new_ann = dict(ann)

        new_ann["id"] = next_ann_id
        new_ann["image_id"] = image_map[ann["image_id"]]
        new_ann["category_id"] = category_map[old_category_id]

        merged["annotations"].append(new_ann)

        next_ann_id += 1

    print(
        f"Dataset {number}: "
        f"{len(data['images'])} images, "
        f"{len(data['annotations'])} annotations"
    )

# Kiểm tra dataset sau merge
issues = verify(merged, images_out)

if issues:
    print(f"\nWARNING: {len(issues)} issues found")

    for issue in issues[:20]:
        print(" -", issue)

    raise ValueError(
        "Merged dataset failed validation. "
        "Please fix issues before continuing."
    )

# Lưu file COCO mới
output_json = out / "annotations_4class.json"
save(output_json, merged)

print("\n========== MERGE COMPLETED ==========")
print(f"Images: {len(merged['images'])}")
print(f"Annotations: {len(merged['annotations'])}")
print(f"Categories: {len(merged['categories'])}")
print(f"Validation issues: {len(issues)}")
print(f"Saved JSON: {output_json}")