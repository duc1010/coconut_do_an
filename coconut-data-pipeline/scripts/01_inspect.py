from pathlib import Path
from collections import Counter
from common import load, verify

# Duyệt qua 2 dataset
for number in (1, 2):

    # Đường dẫn đến folder train
    folder = Path(f"data/dataset_{number}_coconut/train")

    # Đường dẫn đến file annotation COCO
    path = folder / "_annotations.coco.json"

    # Kiểm tra file JSON có tồn tại không
    if not path.is_file():
        print(f"Không tìm thấy file: {path}")
        continue

    # Đọc file JSON
    data = load(path)

    # Đếm số bounding box theo từng class
    counts = Counter(
        a["category_id"] for a in data["annotations"]
    )

    # In tổng số ảnh và bounding box
    print(f"\n========== DATASET {number} ==========")
    print(f"Images: {len(data['images'])}")
    print(f"Annotations: {len(data['annotations'])}")

    # In thông tin từng class
    print("\nClasses:")
    for c in data["categories"]:
        print(
            f"  ID {c['id']}: {c['name']} "
            f"-> {counts[c['id']]} boxes"
        )

    # Kiểm tra lỗi dữ liệu
    # Ảnh nằm trực tiếp trong folder train
    issues = verify(data, folder)

    print(f"\nTotal issues: {len(issues)}")

    # In tối đa 20 lỗi đầu tiên
    for issue in issues[:20]:
        print(" -", issue)

    print("=" * 35)