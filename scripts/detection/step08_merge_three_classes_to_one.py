"""B8: Merge ALL THREE Coconut YOLO classes into ONE class (ID 0).

This is an intentional ALL-CLASS merge:
    dua_can_thu_hoach (0) -> coconut_object (0)
    dua_non          (1) -> coconut_object (0)
    hoa_dua          (2) -> coconut_object (0)

IMPORTANT: Coconut FLOWERS become positive detections too. This is not a
fruit-only detector, and must not be used to count fruits without filtering.

Put in: scripts/detection/step08_merge_three_classes_to_one.py

Preview: python -m scripts.detection.step08_merge_three_classes_to_one --dry-run
Apply:   python -m scripts.detection.step08_merge_three_classes_to_one --apply

Requires only Pillow and matplotlib (already used in B7). Does not edit B7.
Reports include CSV, PNG and JSON suitable for thesis documentation.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
EXPECTED_CLASSES = {"dua_can_thu_hoach", "dua_non", "hoa_dua"}


def index_files(folder: Path, extensions: set[str]) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Required folder missing: {folder}")
    result = {}
    for item in sorted(folder.iterdir()):
        if item.is_file() and item.suffix.lower() in extensions:
            key = item.stem.casefold()
            if key in result:
                raise ValueError(f"Ambiguous file stem in {folder}: {item.stem}")
            result[key] = item
    return result


def get_classes(yaml_path: Path) -> list[str]:
    if not yaml_path.is_file():
        raise FileNotFoundError(yaml_path)
    data = yaml_path.read_text(encoding="utf-8-sig")
    try:
        import yaml
        names = yaml.safe_load(data)["names"]
        if isinstance(names, list):
            return list(map(str, names))
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    except (ImportError, ValueError, TypeError, KeyError, AttributeError):
        pass
    for line in data.splitlines():
        if line.lstrip().startswith("names:"):
            value = ast.literal_eval(line.split(":", 1)[1].strip())
            if isinstance(value, list):
                return list(map(str, value))
    raise ValueError(f"Could not parse names in: {yaml_path}")


def read_labels(path: Path, nc: int) -> list[tuple[int, tuple[float, ...], str, int]]:
    """Returns (class_id, bbox_float_coords, original_coord_tokens, line_number)."""
    rows = []
    for no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Expected YOLO bbox row: {path}:{no}: {line}")
        try:
            cid = int(parts[0])
            coords = tuple(float(p) for p in parts[1:])
        except ValueError as exc:
            raise ValueError(f"Invalid YOLO number: {path}:{no}") from exc
        if not (0 <= cid < nc and all(math.isfinite(v) for v in coords)):
            raise ValueError(f"Invalid class/number: {path}:{no}")
        x, y, w, h = coords
        if w <= 0 or h <= 0 or x - w / 2 < -1e-7 or y - h / 2 < -1e-7 or x + w / 2 > 1 + 1e-7 or y + h / 2 > 1 + 1e-7:
            raise ValueError(f"Invalid bbox geometry: {path}:{no}: {line}")
        rows.append((cid, coords, " ".join(parts[1:]), no))
    return rows


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def load_source(source: Path, original_classes: list[str]) -> dict:
    records = {}
    for split in SPLITS:
        images = index_files(source / split / "images", IMAGE_EXTS)
        labels = index_files(source / split / "labels", {".txt"})
        if not images or images.keys() != labels.keys():
            raise ValueError(f"{split}: images/labels mismatch ({len(images)} vs {len(labels)})")
        annotations = {key: read_labels(labels[key], len(original_classes)) for key in images}
        records[split] = {"images": images, "labels": labels, "annotations": annotations}
    # Input B5 dataset must not have duplicate filename stems across splits.
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            duplicate = records[left]["images"].keys() & records[right]["images"].keys()
            if duplicate:
                raise ValueError(f"B5 split leakage: {left}/{right}: {sorted(duplicate)[:3]}")
    return records


def summarize(records: dict, nc: int) -> dict:
    counts = {}
    for split in SPLITS:
        anns = records[split]["annotations"]
        hist = Counter(cid for rows in anns.values() for cid, _, _, _ in rows)
        per_class_images = Counter(cid for rows in anns.values() for cid in {row[0] for row in rows})
        counts[split] = {"images": len(records[split]["images"]),
                         "labels": len(records[split]["labels"]),
                         "boxes": sum(hist.values()),
                         "class_boxes": {i: hist[i] for i in range(nc)},
                         "class_images": {i: per_class_images[i] for i in range(nc)},
                         "empty_label_images": sum(not rows for rows in anns.values())}
    return counts


def example_image(image_path: Path, rows: list[tuple], title: str,
                  class_count: int) -> Image.Image:
    tile = Image.new("RGB", (590, 388), (244, 247, 251))
    with Image.open(image_path) as im:
        picture = ImageOps.contain(im.convert("RGB"), (566, 334))
    xx = (590 - picture.width) // 2
    yy = 28 + (330 - picture.height) // 2
    tile.paste(picture, (xx, yy))
    draw = ImageDraw.Draw(tile)
    draw.text((9, 8), title[:80], fill=(20, 31, 46))
    palette = [(18, 152, 122), (236, 141, 42), (137, 71, 229)]
    for cid, (x, y, w, h), _, _ in rows:
        color = palette[cid % len(palette)] if class_count > 1 else (20, 154, 125)
        x0, y0 = xx + (x - w / 2) * picture.width, yy + (y - h / 2) * picture.height
        x1, y1 = xx + (x + w / 2) * picture.width, yy + (y + h / 2) * picture.height
        draw.rectangle((x0, y0, x1, y1), outline=color, width=3)
        draw.text((x0 + 2, max(yy, y0 - 12)), str(cid), fill=color)
    return tile


def report_figures(report: Path, before: dict, after: dict, classes: list[str],
                   new_class: str, examples: list[tuple]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = report / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    previous = [sum(before[s]["class_boxes"][cid] for s in SPLITS) for cid in range(3)]
    merged = sum(after[s]["class_boxes"][0] for s in SPLITS)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    ax[0].bar(classes, previous, color=["#23a48b", "#f3b04b", "#996fef"])
    ax[0].set_title("Before B8: three classes (all splits)")
    ax[0].tick_params(axis="x", labelrotation=17)
    ax[1].bar([new_class], [merged], color="#23a48b")
    ax[1].set_title("After B8: ALL boxes mapped to class 0")
    for axis in ax:
        for bar in axis.patches:
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                      f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=11)
        axis.set_ylim(0, merged * 1.15)
        axis.set_ylabel("YOLO bboxes")
    fig.savefig(figs / "class_counts_before_after.png", dpi=170, facecolor="white")
    plt.close(fig)

    if examples:
        canvas = Image.new("RGB", (1180, 388 * len(examples)), "white")
        for i, (left, right) in enumerate(examples):
            canvas.paste(left, (0, i * 388))
            canvas.paste(right, (590, i * 388))
        canvas.save(figs / "annotation_examples_before_after.png")


def run(args: argparse.Namespace) -> tuple[dict, Path]:
    source, target = args.source, args.output
    if source.resolve() == target.resolve():
        raise ValueError("Refusing to overwrite source B7 dataset")
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}. Choose a NEW --output.")
    if not args.class_name.strip() or "'" in args.class_name or "\n" in args.class_name:
        raise ValueError("Invalid output class name")
    original = get_classes(source / "data.yaml")
    if len(original) != 3 or set(original) != EXPECTED_CLASSES:
        raise ValueError(f"Expected original 3 classes, got: {original}")
    rec = load_source(source, original)
    before = summarize(rec, 3)

    new_anns = {}
    image_rows = []
    box_rows = []
    # First build ALL decisions in memory, including the per-bbox audit log.
    for split in SPLITS:
        new_anns[split] = {}
        for key, image_file in sorted(rec[split]["images"].items()):
            old_rows = rec[split]["annotations"][key]
            new_rows = [(0, coords, coord_text, line_no)
                        for _cid, coords, coord_text, line_no in old_rows]
            new_anns[split][key] = new_rows
            counter = Counter(row[0] for row in old_rows)
            image_rows.append({
                "split": split, "image": image_file.name,
                "source_label": rec[split]["labels"][key].name,
                "boxes_before": len(old_rows), "boxes_after": len(new_rows),
                "class0_original": counter[original.index("dua_can_thu_hoach")],
                "class1_original": counter[original.index("dua_non")],
                "class2_original": counter[original.index("hoa_dua")],
                "bbox_removed": 0,
                "decision": "KEEP_IMAGE_AND_REMAP_ALL_BBOX_TO_0",
                "reason": "User requested all three Coconut classes merged into one class; flowers remain positive targets",
            })
            for cid, coords, coord_text, number in old_rows:
                box_rows.append({"split": split, "image": image_file.name,
                                 "label": rec[split]["labels"][key].name,
                                 "line": number, "old_class_id": cid,
                                 "old_class_name": original[cid],
                                 "new_class_id": 0, "new_class_name": args.class_name,
                                 "coords_unchanged": coord_text,
                                 "action": "KEEP_BBOX_REMAP_CLASS_ID",
                                 "reason": "All 3 input classes are merged by explicit user decision"})

    # After-summary: same files/images but remapped annotations.
    converted = {split: {**rec[split], "annotations": new_anns[split]} for split in SPLITS}
    after = summarize(converted, 1)
    for split in SPLITS:
        if after[split]["images"] != before[split]["images"]:
            raise AssertionError(f"{split}: images changed")
        if after[split]["boxes"] != before[split]["boxes"]:
            raise AssertionError(f"{split}: bbox count changed")
        if after[split]["class_boxes"][0] != before[split]["boxes"]:
            raise AssertionError(f"{split}: classes were not fully merged")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report = args.report_root / f"08_merge_one_class_{'preview_' if not args.apply else ''}{stamp}"
    if report.exists():
        raise FileExistsError(report)
    stage_handle = None
    try:
        if args.apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            stage_handle = tempfile.TemporaryDirectory(prefix="B8_STAGING_", dir=target.parent)
            stage = Path(stage_handle.name) / "dataset"
            stage.mkdir()
            for split in SPLITS:
                (stage / split / "images").mkdir(parents=True)
                (stage / split / "labels").mkdir(parents=True)
                for key, im_path in rec[split]["images"].items():
                    out_image = stage / split / "images" / im_path.name
                    shutil.copy2(im_path, out_image)
                    if digest(im_path) != digest(out_image):
                        raise IOError(f"Image changed during copy: {im_path}")
                    out_label = stage / split / "labels" / rec[split]["labels"][key].name
                    out_label.write_text("".join(f"0 {coord_text}\n" for _, _, coord_text, _ in new_anns[split][key]),
                                         encoding="utf-8")
                    parsed = read_labels(out_label, 1)
                    if len(parsed) != len(new_anns[split][key]):
                        raise RuntimeError(f"Saved label has wrong number of boxes: {out_label}")
            yaml_text = (f"path: '{target.resolve().as_posix()}'\n"
                         "train: train/images\nval: val/images\ntest: test/images\n"
                         f"nc: 1\nnames: [{args.class_name!r}]\n")
            (stage / "data.yaml").write_text(yaml_text, encoding="utf-8")
            disk_rec = load_source(stage, [args.class_name])
            if summarize(disk_rec, 1) != after:
                raise RuntimeError("Disk audit failed. Original source remains untouched.")

        report.mkdir(parents=True, exist_ok=False)
        write_csv(report / "class_mapping.csv", ["old_class_id", "old_class_name", "new_class_id", "new_class_name", "reason"], [
            {"old_class_id": i, "old_class_name": name, "new_class_id": 0,
             "new_class_name": args.class_name, "reason": "Explicit 3-to-1 merge; includes flowers"}
            for i, name in enumerate(original)
        ])
        write_csv(report / "per_image_changes.csv", list(image_rows[0]), image_rows)
        write_csv(report / "per_bbox_mapping.csv", list(box_rows[0]), box_rows)
        split_rows = []
        class_rows = []
        for split in SPLITS:
            b, a = before[split], after[split]
            split_rows.append({"split": split, "images_before": b["images"],
                               "images_after": a["images"], "labels_before": b["labels"],
                               "labels_after": a["labels"], "bbox_before": b["boxes"],
                               "bbox_after": a["boxes"], "bbox_removed": 0,
                               "empty_labels_before": b["empty_label_images"],
                               "empty_labels_after": a["empty_label_images"]})
            for i, name in enumerate(original):
                class_rows.append({"split": split, "original_class_id": i,
                                   "original_class_name": name,
                                   "bbox_before": b["class_boxes"][i],
                                   "merged_class_id": 0, "merged_class_name": args.class_name,
                                   "bbox_contributed_to_merged_class": b["class_boxes"][i]})
            class_rows.append({"split": split, "original_class_id": "ALL",
                               "original_class_name": "TOTAL", "bbox_before": b["boxes"],
                               "merged_class_id": 0, "merged_class_name": args.class_name,
                               "bbox_contributed_to_merged_class": a["class_boxes"][0]})
        write_csv(report / "split_before_after.csv", list(split_rows[0]), split_rows)
        write_csv(report / "class_before_after.csv", list(class_rows[0]), class_rows)

        # Include examples from EACH original class (2 per category when available).
        comparisons = []
        selected = set()
        for class_name in ("dua_can_thu_hoach", "dua_non", "hoa_dua"):
            cid = original.index(class_name)
            chosen = 0
            for split in SPLITS:
                for key, img in sorted(rec[split]["images"].items()):
                    if (split, key) in selected:
                        continue
                    old_rows = rec[split]["annotations"][key]
                    if cid not in {row[0] for row in old_rows}:
                        continue
                    selected.add((split, key))
                    comparisons.append((
                        example_image(img, old_rows, f"BEFORE: {class_name} / {split}", 3),
                        example_image(img, new_anns[split][key], f"AFTER: {args.class_name}", 1)))
                    chosen += 1
                    if chosen == 2:
                        break
                if chosen == 2:
                    break
        report_figures(report, before, after, original, args.class_name, comparisons)
        state = {"status": "PASS", "mode": "APPLY" if args.apply else "DRY_RUN",
                 "source": str(source.resolve()), "dataset_created": str(target.resolve()) if args.apply else None,
                 "report": str(report.resolve()), "original_names": original,
                 "new_names": [args.class_name], "class_mapping": {str(i): 0 for i in range(3)},
                 "before": before, "after": after, "images_removed": 0, "boxes_removed": 0,
                 "critical_note": "All flower annotations remain POSITIVE. This class is NOT equivalent to fruit-only coconut counting.",
                 "source_modified": False, "geometry_changed": False}
        (report / "validation.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.apply:
            if target.exists():
                raise FileExistsError(target)
            stage.rename(target)
        return state, report
    finally:
        if stage_handle is not None:
            stage_handle.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--dry-run", action="store_true", help="Preview only (default)")
    options.add_argument("--apply", action="store_true", help="Create a new one-class dataset")
    parser.add_argument("--source", type=Path, default=Path("data/detection/processed/dataset_split_augmented"))
    parser.add_argument("--output", type=Path, default=Path("data/detection/processed/dataset_split_one_class"))
    parser.add_argument("--report-root", type=Path, default=Path("reports/data_processing"))
    parser.add_argument("--class-name", default="coconut_object")
    args = parser.parse_args()
    data, report = run(args)
    print("\n=== B8 MERGE ALL 3 CLASSES TO 1: PASSED ===")
    print("Mode:", data["mode"])
    print("Mapping: dua_can_thu_hoach + dua_non + hoa_dua -> class 0 /", args.class_name)
    for split in SPLITS:
        b = data["before"][split]
        a = data["after"][split]
        print(f"{split.upper():5s}: images {b['images']} -> {a['images']} | "
              f"boxes {b['boxes']} -> {a['boxes']} | merged class 0={a['class_boxes'][0]}")
    print("Images removed: 0 | Boxes removed: 0 | Geometry changed: NO")
    print("DATASET:", data["dataset_created"] or "not created (DRY-RUN)")
    print("CSV, JSON, PNG:", report.resolve())
    print("SOURCE B7, B5/B6, B4, RAW: UNCHANGED")
    print("WARNING: Flowers are now positive detections, NOT excluded fruits.")


if __name__ == "__main__":
    main()
