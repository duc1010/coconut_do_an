"""Step 01 - Read-only statistics for coconut YOLO object detection RAW data.

Place at: scripts/detection/step01_dataset_statistics.py
Run from the project root:
    python -m scripts.detection.step01_dataset_statistics

Requirements: pip install matplotlib

Reads ONLY data/detection/raw/{images,labels,data.yaml}.
Writes ONLY reports/data_processing/01_statistics/.
Does not clean, split, move, or delete images or labels.
"""

from __future__ import annotations

import argparse
import ast
import csv
from collections import Counter
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_class_names(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing class mapping: {path}")

    # Prefer PyYAML if installed, but it is not required for Roboflow inline YAML.
    try:
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        raw_names = data["names"]
        if isinstance(raw_names, dict):
            return [str(raw_names[k]) for k in sorted(raw_names, key=lambda k: int(k))]
        if isinstance(raw_names, list):
            return [str(name) for name in raw_names]
    except (ImportError, AttributeError, KeyError, ValueError, TypeError):
        pass

    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip().startswith("names:"):
            value = line.split(":", 1)[1].strip()
            if value.startswith("["):
                names = ast.literal_eval(value)
                if isinstance(names, list):
                    return list(map(str, names))
    raise ValueError("Cannot read class names from data.yaml; expected names: ['a', 'b', ...]")


def save_csv(path: Path, fields: list[str], records: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def build_charts(folder: Path, names: list[str], box_counts: Counter,
                 image_counts: Counter, image_total: int, annotation_total: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids = list(range(len(names)))
    values = [box_counts[i] for i in ids]
    percentages = [100 * n / max(1, sum(values)) for n in values]

    fig, ax = plt.subplots(figsize=(12, 6.4), layout="constrained")
    bars = ax.barh(names[::-1], values[::-1], color="#268f85")
    ax.set_xlabel("Bounding boxes (YOLO detection rows)")
    ax.set_title("COCONUT DETECTION — RAW CLASS DISTRIBUTION", weight="bold", fontsize=16)
    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)
    for bar, count, percentage in zip(bars, values[::-1], percentages[::-1]):
        ax.text(bar.get_width() + max(values + [1]) * 0.014,
                bar.get_y() + bar.get_height() / 2,
                f"{count:,}  ({percentage:.2f}%)", va="center", fontsize=11)
    ax.set_xlim(0, max(values + [1]) * 1.27)
    fig.savefig(folder / "class_distribution_before.png", dpi=180, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.5))
    axes[0].bar(["Images", "Nonempty rows"], [image_total, annotation_total],
                color=["#2e84bd", "#e19a4f"], width=0.53)
    axes[0].set_title("Dataset size", weight="bold")
    axes[0].grid(axis="y", alpha=0.20)
    axes[0].set_axisbelow(True)
    for i, val in enumerate([image_total, annotation_total]):
        axes[0].text(i, val, f"{val:,}", ha="center", va="bottom", fontsize=12, weight="bold")

    axes[1].barh(names[::-1], [image_counts[i] for i in ids][::-1], color="#6a88cb")
    axes[1].set_title("Images containing each class", weight="bold")
    axes[1].grid(axis="x", alpha=.2)
    axes[1].set_axisbelow(True)
    axes[1].set_xlim(0, max([image_counts[i] for i in ids] + [1]) * 1.24)
    for i, val in enumerate([image_counts[i] for i in ids][::-1]):
        axes[1].text(val + 6, i, f"{val:,}", va="center", fontsize=10)
    fig.suptitle("COCONUT DETECTION — RAW DATA OVERVIEW", weight="bold", fontsize=16)
    fig.subplots_adjust(left=.08, right=.96, bottom=.16, top=.82, wspace=.68)
    fig.savefig(folder / "dataset_overview_before.png", dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="B1: report RAW detection dataset statistics only")
    parser.add_argument("--raw", default="data/detection/raw",
                        help="RAW directory containing images, labels, data.yaml")
    parser.add_argument("--output", default="reports/data_processing/01_statistics",
                        help="New or empty report directory")
    args = parser.parse_args()

    root = Path.cwd()
    raw = (root / args.raw).resolve()
    image_dir, label_dir = raw / "images", raw / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Expected image/label directories in: {raw}")
    names = load_class_names(raw / "data.yaml")
    if not names:
        raise ValueError("The YAML class list is empty")

    output = (root / args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Report is not empty: {output}. Use a NEW --output path.")

    images = [file for file in image_dir.rglob("*")
              if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS]
    labels = list(label_dir.rglob("*.txt"))
    image_stems = [file.stem for file in images]
    label_stems = [file.stem for file in labels]
    if len(set(image_stems)) != len(images) or len(set(label_stems)) != len(labels):
        raise ValueError("Duplicate filenames with the same stem; cannot uniquely match images/labels")

    label_by_stem = {file.stem: file for file in labels}
    box_counts = Counter()
    image_counts = Counter()
    bbox_rows = 0
    nonempty_rows = 0
    non_bbox_rows = 0
    class_id_outside_yaml = 0
    per_image = []

    for image_path in sorted(images):
        this_image = Counter()
        rows_in_file = 0
        label_path = label_by_stem.get(image_path.stem)
        if label_path:
            for raw_line in label_path.read_text(encoding="utf-8-sig").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                nonempty_rows += 1
                rows_in_file += 1
                values = line.split()
                try:
                    class_id = int(values[0])
                    if values[0] != str(class_id):
                        raise ValueError("Invalid class ID")
                except (ValueError, IndexError):
                    non_bbox_rows += 1
                    continue
                if len(values) != 5:
                    non_bbox_rows += 1
                    continue
                try:
                    [float(v) for v in values[1:]]
                except ValueError:
                    non_bbox_rows += 1
                    continue
                if not 0 <= class_id < len(names):
                    class_id_outside_yaml += 1
                    continue
                bbox_rows += 1
                box_counts[class_id] += 1
                this_image[class_id] += 1
        image_counts.update(this_image.keys())
        record = {"image": image_path.name,
                  "label": label_path.name if label_path else "",
                  "nonempty_rows": rows_in_file,
                  "bbox_rows": sum(this_image.values())}
        record.update({f"class_{i}_boxes": this_image[i] for i in range(len(names))})
        per_image.append(record)

    image_set, label_set = set(image_stems), set(label_stems)
    summary = {
        "image_files": len(images),
        "label_files": len(labels),
        "images_with_matching_label_file": len(image_set & label_set),
        "images_without_label_file": len(image_set - label_set),
        "label_files_without_image": len(label_set - image_set),
        "nonempty_annotation_rows_for_images": nonempty_rows,
        "yolo_bbox_format_rows_for_images": bbox_rows,
        "non_bbox_format_rows_for_images": non_bbox_rows,
        "bbox_rows_with_class_outside_yaml": class_id_outside_yaml,
        "number_of_classes": len(names),
    }
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "summary_before.csv", ["metric", "value"],
             [{"metric": k, "value": v} for k, v in summary.items()])
    save_csv(output / "class_statistics_before.csv",
             ["class_id", "class_name", "bbox_rows", "images_containing_class", "bbox_percentage"],
             [{"class_id": i, "class_name": name, "bbox_rows": box_counts[i],
               "images_containing_class": image_counts[i],
               "bbox_percentage": f"{100 * box_counts[i] / max(1, bbox_rows):.2f}"}
              for i, name in enumerate(names)])
    save_csv(output / "image_statistics_before.csv",
             ["image", "label", "nonempty_rows", "bbox_rows"] +
             [f"class_{i}_boxes" for i in range(len(names))], per_image)
    build_charts(output, names, box_counts, image_counts, len(images), nonempty_rows)

    print("\n=== B1: RAW DETECTION DATA STATISTICS ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("\nCLASS STATISTICS (bbox-format rows; B2 will assess validity):")
    for i, name in enumerate(names):
        print(f"  ID {i} - {name}: {box_counts[i]} bbox rows | {image_counts[i]} images")
    print(f"\nSaved 3 CSV + 2 PNG to: {output}")
    print("RAW DATA UNCHANGED. B1 does NOT determine whether each bbox is valid.")


if __name__ == "__main__":
    main()
