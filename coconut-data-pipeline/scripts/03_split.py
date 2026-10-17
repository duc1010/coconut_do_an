import random
from pathlib import Path
from shutil import copy2
from collections import Counter, defaultdict
from common import load, save, verify, CLASSES

SEED = 42
rng = random.Random(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
source = BASE_DIR / "output" / "merged"
data = load(source / "annotations_4class.json")

images = data["images"]
annotations = data["annotations"]

# 1. Thu thập class xuất hiện trong từng ảnh
labels = {im["id"]: set() for im in images}
anns_by_image = defaultdict(list)

for ann in annotations:
    iid = ann["image_id"]
    labels[iid].add(ann["category_id"])
    anns_by_image[iid].append(ann)

# 2. Đếm số ảnh chứa từng class
class_ids = [c["id"] for c in data["categories"]]
image_counts = Counter(
    c for classes in labels.values() for c in classes
)

# 3. Xác định số ảnh mỗi tập
N = len(images)
limits = {
    "train": round(N * 0.70),
    "val": round(N * 0.15)
}
limits["test"] = N - limits["train"] - limits["val"]

ratios = {
    split: limit / N
    for split, limit in limits.items()
}

targets = {
    split: {
        c: image_counts[c] * ratios[split]
        for c in class_ids
    }
    for split in limits
}

# 4. Xếp ảnh chứa class hiếm lên trước
ids = [im["id"] for im in images]
rng.shuffle(ids)

ids.sort(
    key=lambda iid: (
        min(
            (image_counts[c] for c in labels[iid]),
            default=10**9
        ),
        -len(labels[iid])
    )
)

# 5. Greedy assignment
assigned = {s: [] for s in limits}
current = {s: Counter() for s in limits}

for iid in ids:
    eligible = [
        s for s in limits
        if len(assigned[s]) < limits[s]
    ]

    def score(split):
        # Ưu tiên class còn thiếu so với mục tiêu
        gain = sum(
            max(0, targets[split][c] - current[split][c])
            / max(1, image_counts[c])
            for c in labels[iid]
        )

        # Ưu tiên tập còn nhiều chỗ trống
        remaining = (
            limits[split] - len(assigned[split])
        ) / limits[split]

        return (gain, remaining)

    chosen = max(eligible, key=score)

    assigned[chosen].append(iid)
    current[chosen].update(labels[iid])

# 6. Kiểm tra không trùng image ID giữa các tập
train_ids = set(assigned["train"])
val_ids = set(assigned["val"])
test_ids = set(assigned["test"])

assert not (train_ids & val_ids)
assert not (train_ids & test_ids)
assert not (val_ids & test_ids)
assert len(train_ids | val_ids | test_ids) == N

# 7. Xuất ảnh và COCO annotations
lookup = {im["id"]: im for im in images}

for split, selected in assigned.items():
    dst = BASE_DIR / "output" / "split" / split
    images_dst = dst / "images"
    images_dst.mkdir(parents=True, exist_ok=True)

    selected_ids = set(selected)

    subset = {
        "images": [lookup[i] for i in selected],
        "annotations": [
            ann
            for iid in selected
            for ann in anns_by_image[iid]
        ],
        "categories": data["categories"]
    }

    for im in subset["images"]:
        src = source / "images" / im["file_name"]
        dst_file = images_dst / im["file_name"]
        copy2(src, dst_file)

    save(dst / "annotations_4class.json", subset)

    issues = verify(subset, images_dst)

    box_counts = Counter(
        ann["category_id"]
        for ann in subset["annotations"]
    )

    print(f"\n========== {split.upper()} ==========")
    print(f"Images: {len(subset['images'])}")
    print(f"Boxes: {len(subset['annotations'])}")
    print(f"Validation issues: {len(issues)}")

    print("Class distribution:")
    for c in data["categories"]:
        cid = c["id"]
        print(
            f"  {c['name']}: "
            f"{current[split][cid]} images, "
            f"{box_counts[cid]} boxes"
        )

    if issues:
        for issue in issues[:20]:
            print(" -", issue)
        raise ValueError(f"Validation failed for {split}")

print("\nSPLIT COMPLETED!")