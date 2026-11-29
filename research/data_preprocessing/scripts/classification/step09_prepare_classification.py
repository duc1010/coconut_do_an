"""B9: Create 3-class classification crops from B5/B6 ORIGINAL split.

Copy this script to scripts/classification/step09_prepare_classification.py.

python -m scripts.classification.step09_prepare_classification --dry-run
python -m scripts.classification.step09_prepare_classification --apply

Requirements: Pillow, matplotlib (for report figures).

One YOLO bbox -> one square, context-expanded, 1080 x 1080 image.
The crop is square BEFORE resizing, so no aspect-ratio distortion occurs.
The crop may be padded if the square crosses image boundaries.
Input B5/B6 and all earlier/later datasets are NEVER modified.
Classification augmentation (if needed) should be applied to TRAIN crops in a
separate step, never to VAL or TEST.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps, ImageDraw


SPLITS = ("train", "val", "test")
CLASS_MAP = {
    "dua_can_thu_hoach": "mature_coconut",
    "dua_non": "young_coconut",
    "hoa_dua": "coconut_flower",
}
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def names_from_yaml(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8-sig")
    try:
        import yaml
        result = yaml.safe_load(text)["names"]
        if isinstance(result, dict):
            return [str(result[k]) for k in sorted(result, key=lambda k: int(k))]
        if isinstance(result, list):
            return list(map(str, result))
    except (ImportError, KeyError, TypeError, ValueError, AttributeError):
        pass
    import ast
    for line in text.splitlines():
        if line.strip().startswith("names:"):
            raw = line.split(":", 1)[1].strip()
            result = ast.literal_eval(raw)
            if isinstance(result, list):
                return list(map(str, result))
    raise ValueError(f"Cannot parse class names from {path}")


def index_folder(path: Path, suffixes: set[str]) -> dict[str, Path]:
    if not path.is_dir():
        raise FileNotFoundError(path)
    result: dict[str, Path] = {}
    for item in sorted(path.iterdir()):
        if item.is_file() and item.suffix.lower() in suffixes:
            stem = item.stem.casefold()
            if stem in result:
                raise ValueError(f"Duplicate image stem in {path}: {item.stem}")
            result[stem] = item
    return result


def read_boxes(path: Path, nc: int) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line_num, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        parts = raw.split()
        if len(parts) != 5:
            raise ValueError(f"Non-bbox YOLO annotation {path}:{line_num}: {raw}")
        try:
            cid = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(f"Invalid bbox {path}:{line_num}: {raw}") from exc
        eps = 1e-6
        if (not 0 <= cid < nc or not all(map(math.isfinite, (x, y, w, h)))
                or w <= 0 or h <= 0 or x - w / 2 < -eps or y - h / 2 < -eps
                or x + w / 2 > 1 + eps or y + h / 2 > 1 + eps):
            raise ValueError(f"Invalid bbox geometry {path}:{line_num}: {raw}")
        boxes.append((cid, x, y, w, h))
    return boxes


def square_bounds(box: tuple[int, float, float, float, float], image_w: int,
                  image_h: int, context: float) -> tuple[int, int, int, int]:
    """Return integer square bounds; padding later keeps object from clipping."""
    _, xc, yc, ww, hh = box
    cx, cy = xc * image_w, yc * image_h
    side = max(2, math.ceil(max(ww * image_w, hh * image_h) * context))
    left = math.floor(cx - side / 2)
    top = math.floor(cy - side / 2)
    # Keep square inside image where possible without shifting its content.
    if side <= image_w:
        left = min(max(left, 0), image_w - side)
    if side <= image_h:
        top = min(max(top, 0), image_h - side)
    return left, top, left + side, top + side


def make_crop(im: Image.Image, bounds: tuple[int, int, int, int],
              output_size: int, fill=(114, 114, 114)) -> Image.Image:
    left, top, right, bottom = bounds
    side = right - left
    square = Image.new("RGB", (side, side), fill)
    a, b, c, d = max(0, left), max(0, top), min(im.width, right), min(im.height, bottom)
    if c > a and d > b:
        patch = im.crop((a, b, c, d))
        square.paste(patch, (a - left, b - top))
    return square.resize((output_size, output_size), Image.Resampling.LANCZOS)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def inspect_source(source: Path, context: float) -> tuple[list[dict], dict, list[str]]:
    names = names_from_yaml(source / "data.yaml")
    if len(names) != 3 or set(names) != set(CLASS_MAP):
        raise ValueError(f"B9 needs B5/B6 THREE classes, got {names}; do not use B8 one-class")
    records = []
    stats = {}
    seen_stems = set()
    for split in SPLITS:
        images = index_folder(source / split / "images", EXTS)
        labels = index_folder(source / split / "labels", {".txt"})
        if not images or images.keys() != labels.keys():
            raise ValueError(f"{split}: image-label pairing mismatch: {len(images)} / {len(labels)}")
        overlap = seen_stems.intersection(images)
        if overlap:
            raise ValueError(f"Image stem overlaps across splits: {sorted(overlap)[:3]}")
        seen_stems.update(images)
        counts = Counter()
        empty = 0
        for stem, image_path in sorted(images.items()):
            boxes = read_boxes(labels[stem], 3)
            if not boxes:
                empty += 1
            try:
                with Image.open(image_path) as raw:
                    image_w, image_h = ImageOps.exif_transpose(raw).size
            except Exception as exc:
                raise ValueError(f"Cannot decode image: {image_path}") from exc
            if image_w <= 0 or image_h <= 0:
                raise ValueError(f"Invalid image dimensions: {image_path}")
            for idx, box in enumerate(boxes):
                cid = box[0]
                bounds = square_bounds(box, image_w, image_h, context)
                if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                    raise ValueError(f"Invalid crop: {image_path}, bbox {idx}")
                target_name = f"{image_path.stem}__box{idx + 1:04d}.jpg"
                records.append({
                    "split": split, "class_id": cid, "class_name": CLASS_MAP[names[cid]],
                    "source_image": str(image_path), "source_label": str(labels[stem]),
                    "bbox_index": idx + 1, "x": box[1], "y": box[2],
                    "w": box[3], "h": box[4], "image_width": image_w,
                    "image_height": image_h, "crop_left": bounds[0],
                    "crop_top": bounds[1], "crop_right": bounds[2],
                    "crop_bottom": bounds[3], "crop_file": target_name,
                })
                counts[CLASS_MAP[names[cid]]] += 1
        stats[split] = {
            "source_images": len(images), "source_labels": len(labels),
            "source_bboxes": sum(counts.values()), "crop_images": sum(counts.values()),
            "empty_label_images": empty,
            "by_class": {name: counts[name] for name in CLASS_MAP.values()},
        }
    return records, stats, names


def create_report(report: Path, records: list[dict], stats: dict,
                  args: argparse.Namespace, mode: str, examples: list[tuple]) -> None:
    report.mkdir(parents=True, exist_ok=False)
    manifest_fields = ["split", "class_id", "class_name", "source_image", "source_label",
                       "bbox_index", "x", "y", "w", "h", "image_width", "image_height",
                       "crop_left", "crop_top", "crop_right", "crop_bottom", "crop_file"]
    write_csv(report / "crop_manifest.csv", records, manifest_fields)
    stat_rows = []
    for split in SPLITS:
        detail = stats[split]
        for cls, count in detail["by_class"].items():
            stat_rows.append({"split": split, "class_name": cls, "source_images": detail["source_images"],
                              "source_bboxes": count, "generated_crops": count})
    write_csv(report / "split_class_statistics.csv", stat_rows,
              ["split", "class_name", "source_images", "source_bboxes", "generated_crops"])
    summary = {"step": "B9", "status": "PASSED", "mode": mode,
               "source": str(args.source), "output": str(args.output) if mode == "APPLY" else None,
               "square_crop": True, "context_scale": args.context,
               "output_size": [args.size, args.size], "resize_filter": "LANCZOS",
               "padding_color_rgb": [114, 114, 114], "splits": stats,
               "total_source_boxes": len(records), "total_crop_images": len(records),
               "source_dataset_unchanged": True,
               "note": "B9 prepares classification crops; manual review/removal is B10."}
    (report / "validation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (report / "HOW_TO_REVIEW_B9.txt").write_text(
        "B9 CLASSIFICATION CROP REVIEW\n\n"
        "1. Review crop_manifest.csv: source image, class, bbox number and crop bounds.\n"
        "2. Check figures/class_distribution.png and crop_examples.png.\n"
        "3. Check 1080 x 1080 pixels, square crop with bbox context margin.\n"
        "4. Check images near boundaries: gray padding is intentional to avoid clipping.\n"
        "5. Do not delete crops directly in B9. B10 does manual class/quality review.\n"
        "6. Source must be B5/B6 dataset_split, NEVER B8 one-class labels.\n"
        "7. Augmentation for Classification must be TRAIN-only in a separate step.\n",
        encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    classes = list(CLASS_MAP.values())
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    xs = list(range(len(classes)))
    bottom = [0] * len(classes)
    palette = {"train": "#137d52", "val": "#e6a13b", "test": "#5184bb"}
    for split in SPLITS:
        vals = [stats[split]["by_class"][c] for c in classes]
        ax.bar(xs, vals, bottom=bottom, label=split.upper(), color=palette[split])
        for i, value in enumerate(vals):
            if value:
                ax.text(i, bottom[i] + value / 2, str(value), ha="center", va="center", fontsize=9)
        bottom = [a + b for a, b in zip(bottom, vals)]
    ax.set_xticks(xs, classes)
    ax.set_title("B9: classification crops by class and split")
    ax.set_ylabel("Number of crops (one per YOLO bbox)")
    ax.legend()
    for i, value in enumerate(bottom):
        ax.text(i, value + max(bottom) * .01, str(value), ha="center", fontsize=11)
    ax.set_ylim(0, max(bottom) * 1.12)
    fig.savefig(report / "class_distribution.png", dpi=170, facecolor="white")
    plt.close(fig)
    if examples:
        thumbs = []
        for label, preview in examples:
            tile = Image.new("RGB", (340, 370), "white")
            tile.paste(preview.resize((320, 320), Image.Resampling.LANCZOS), (10, 10))
            ImageDraw.Draw(tile).text((10, 342), label, fill=(25, 35, 50))
            thumbs.append(tile)
        columns = min(3, len(thumbs))
        rows = math.ceil(len(thumbs) / columns)
        sheet = Image.new("RGB", (columns * 340, rows * 370), "white")
        for idx, tile in enumerate(thumbs):
            sheet.paste(tile, ((idx % columns) * 340, (idx // columns) * 370))
        sheet.save(report / "crop_examples.png")


def run(args: argparse.Namespace) -> tuple[dict, Path]:
    if args.context < 1 or not math.isfinite(args.context):
        raise ValueError("--context must be finite and at least 1.0")
    if args.size <= 0:
        raise ValueError("--size must be positive")
    source = args.source.resolve()
    output = args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Output must not be inside source, nor source inside output")
    if args.apply and output.exists():
        raise FileExistsError(f"Output already exists: {output}. Use a NEW --output; never overwrite B9.")
    records, stats, _ = inspect_source(source, args.context)
    if not records:
        raise ValueError("No YOLO boxes to crop")
    mode = "APPLY" if args.apply else "DRY_RUN"
    report = args.reports / ("09_classification_crops_" + ("preview_" if not args.apply else "")
                             + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    # Stage whole output before exposing it as final. Never overwrite existing data.
    stage = None
    examples = []
    try:
        if args.apply:
            output.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=".b9_staging_", dir=output.parent))
        last_path = None
        im = None
        try:
            for record in records:
                src = Path(record["source_image"])
                if args.apply or len(examples) < 9:
                    if src != last_path:
                        if im is not None:
                            im.close()
                        with Image.open(src) as raw:
                            im = ImageOps.exif_transpose(raw).convert("RGB")
                        last_path = src
                    bounds = (record["crop_left"], record["crop_top"],
                              record["crop_right"], record["crop_bottom"])
                    cropped = make_crop(im, bounds, args.size)
                    if args.apply:
                        destination = (stage / record["split"] / record["class_name"]
                                       / record["crop_file"])
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        cropped.save(destination, format="JPEG", quality=93, subsampling=0)
                    if len(examples) < 9 and not any(
                            label.startswith(record["split"] + "/" + record["class_name"])
                            for label, _ in examples):
                        examples.append((f'{record["split"]}/{record["class_name"]}', cropped.copy()))
                    cropped.close()
        finally:
            if im is not None:
                im.close()
        if args.apply:
            actual = {s: Counter() for s in SPLITS}
            for path in stage.rglob("*.jpg"):
                actual[path.relative_to(stage).parts[0]][path.parent.name] += 1
            for split in SPLITS:
                for cls, expected in stats[split]["by_class"].items():
                    if actual[split][cls] != expected:
                        raise ValueError(f"Output count mismatch: {split}/{cls}")
        create_report(report, records, stats, args, mode, examples)
        if args.apply:
            (stage / "README_B9.txt").write_text(
                "B9 classification crops; one crop per bbox from B5/B6 dataset_split.\n"
                "Square expanded crop, 1080x1080. TRAIN/VAL/TEST never mix.\n"
                "No manual review done here; B10 follows.\n", encoding="utf-8")
            stage.rename(output)
            stage = None
        return stats, report
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description="B9: 3-class classification crops from B5/B6")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--apply", action="store_true")
    parser.add_argument("--source", type=Path,
                        default=Path("data/detection/processed/dataset_split"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/classification/processed/dataset_crops_from_b5b6"))
    parser.add_argument("--reports", type=Path, default=Path("reports/data_processing"))
    parser.add_argument("--context", type=float, default=1.2,
                        help="Square side = max(bbox W,H) * context (default 1.2)")
    parser.add_argument("--size", type=int, default=1080)
    args = parser.parse_args()
    stats, report = run(args)
    print("\n=== B9 CLASSIFICATION CROP PREPARATION: PASSED ===")
    print("Mode:", "APPLY" if args.apply else "DRY_RUN")
    print("Method: context-expanded SQUARE crop -> 1080x1080 (LANCZOS), pad at borders")
    for split in SPLITS:
        s = stats[split]
        print(f'{split.upper():5}: source images={s["source_images"]} | YOLO boxes={s["source_bboxes"]} | crops={s["crop_images"]}')
        print("       " + " | ".join(f"{name}={count}" for name, count in s["by_class"].items()))
    print("TOTAL CROPS:", sum(s["crop_images"] for s in stats.values()))
    print("DATASET:", args.output.resolve() if args.apply else "not created (DRY-RUN)")
    print("CSV, JSON, PNG:", report.resolve())
    print("B5/B6, B7, B8, RAW, previous datasets: UNCHANGED")


if __name__ == "__main__":
    main()
