from pathlib import Path
from copy import deepcopy
from collections import Counter
from common import load, save, verify

# Thư mục gốc project
BASE_DIR = Path(__file__).resolve().parent.parent

# Đường dẫn của từng tập dữ liệu
SOURCES = {
    "train": BASE_DIR / "output" / "augmented" / "train",
    "val": BASE_DIR / "output" / "split" / "val",
    "test": BASE_DIR / "output" / "split" / "test"
}

# Thông tin class mới
COCONUT_CATEGORY = {
    "id": 1,
    "name": "coconut",
    "supercategory": "none"
}

for split, folder in SOURCES.items():

    # Đọc annotation 4 class
    input_json = folder / "annotations_4class.json"
    data = load(input_json)

    # Tạo bản sao để không sửa dữ liệu gốc
    one = deepcopy(data)

    # Chuyển tất cả annotation sang class coconut
    for ann in one["annotations"]:
        ann["category_id"] = 1

    # Chỉ giữ lại 1 category
    one["categories"] = [COCONUT_CATEGORY.copy()]

    # Kiểm tra dữ liệu sau chuyển đổi
    issues = verify(one, folder / "images")

    if issues:
        print(f"\nERROR: {split} has {len(issues)} issues")
        for issue in issues[:20]:
            print(" -", issue)
        raise ValueError(f"Validation failed: {split}")

    # Lưu JSON mới, không ghi đè JSON 4 class
    output_json = folder / "annotations_1class.json"
    save(output_json, one)

    # Đếm số lượng bbox theo class
    counts = Counter(
        ann["category_id"]
        for ann in one["annotations"]
    )

    print(f"\n========== {split.upper()} ==========")
    print(f"Images: {len(one['images'])}")
    print(f"Coconut boxes: {counts[1]}")
    print(f"Categories: {len(one['categories'])}")
    print(f"Validation issues: {len(issues)}")
    print(f"Saved: {output_json}")

print("\nONE-CLASS CONVERSION COMPLETED!")