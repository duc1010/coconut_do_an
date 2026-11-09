"""B7 - Class-aware offline augmentation for Coconut YOLO detection.

Put this file at scripts/detection/step07_augment_train.py in your project.

Preview: python -m scripts.detection.step07_augment_train --dry-run
Apply:   python -m scripts.detection.step07_augment_train --apply

Only TRAIN images are augmented. Originals and VAL/TEST are copied unchanged.
All generated YOLO boxes undergo the same geometric transformations as images.
Requires: pillow, matplotlib, numpy (already installed in user's .venv).
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import random
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageOps


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
CLASSES_TO_AUGMENT = ("hoa_dua", "dua_non")


def index_files(folder: Path, extensions: set[str]) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")
    found: dict[str, Path] = {}
    for item in sorted(folder.iterdir()):
        if item.is_file() and item.suffix.lower() in extensions:
            key = item.stem.casefold()
            if key in found:
                raise ValueError(f"Duplicate image stem in {folder}: {item.name}")
            found[key] = item
    return found


def class_names(yaml_path: Path) -> list[str]:
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing YAML: {yaml_path}")
    text = yaml_path.read_text(encoding="utf-8-sig")
    try:
        import yaml
        obj = yaml.safe_load(text)
        values = obj["names"]
        if isinstance(values, dict):
            return [str(values[k]) for k in sorted(values, key=lambda x: int(x))]
        if isinstance(values, list):
            return list(map(str, values))
    except (ImportError, ValueError, KeyError, TypeError, AttributeError):
        pass
    for line in text.splitlines():
        if line.lstrip().startswith("names:"):
            value = ast.literal_eval(line.split(":", 1)[1].strip())
            if isinstance(value, list):
                return list(map(str, value))
    raise ValueError(f"Cannot parse class names in {yaml_path}")


def read_boxes(path: Path, nc: int) -> list[tuple[int, float, float, float, float]]:
    result: list[tuple[int, float, float, float, float]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid YOLO row at {path}:{number}: {line}")
        try:
            cid = int(parts[0])
            x, y, w, h = (float(p) for p in parts[1:])
        except ValueError as exc:
            raise ValueError(f"Invalid YOLO number at {path}:{number}") from exc
        if not (0 <= cid < nc and all(math.isfinite(z) for z in (x, y, w, h))):
            raise ValueError(f"Invalid class/number at {path}:{number}")
        if (w <= 0 or h <= 0 or x - w / 2 < -1e-7 or y - h / 2 < -1e-7
                or x + w / 2 > 1 + 1e-7 or y + h / 2 > 1 + 1e-7):
            raise ValueError(f"Invalid YOLO bbox at {path}:{number}: {line}")
        result.append((cid, x, y, w, h))
    return result


def write_boxes(path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    path.write_text("".join(f"{cid} {x:.12f} {y:.12f} {w:.12f} {h:.12f}\n"
                            for cid, x, y, w, h in boxes), encoding="utf-8")


def save_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for data in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def inspect_split(dataset: Path, nc: int) -> tuple[dict, dict]:
    """Validate every image/label pair; do not invent missing labels."""
    files = {}
    annotations = {}
    for split in SPLITS:
        images = index_files(dataset / split / "images", IMAGE_EXTS)
        labels = index_files(dataset / split / "labels", {".txt"})
        if not images or images.keys() != labels.keys():
            raise ValueError(f"B5 {split}: image/label mismatch: {len(images)} vs {len(labels)}")
        files[split] = (images, labels)
        annotations[split] = {key: read_boxes(labels[key], nc) for key in images}
    overlap = {p.stem.casefold() for p in files["train"][0].values()} & {
        p.stem.casefold() for split in ("val", "test") for p in files[split][0].values()
    }
    if overlap:
        raise ValueError(f"B5 split name leakage detected: {list(sorted(overlap))[:3]}")
    return files, annotations


def summary(annotations: dict, nc: int) -> dict:
    output = {}
    for split in SPLITS:
        boxes = Counter(b[0] for rows in annotations[split].values() for b in rows)
        images = Counter(c for rows in annotations[split].values() for c in {b[0] for b in rows})
        output[split] = {
            "images": len(annotations[split]),
            "labels": len(annotations[split]),
            "boxes": sum(boxes.values()),
            "class_boxes": {i: boxes[i] for i in range(nc)},
            "class_images": {i: images[i] for i in range(nc)},
        }
    return output


def make_plan(files: dict, ann: dict, flower: int, young: int, flower_copies: int,
              young_copies: int, seed: int) -> list[dict]:
    plan: list[dict] = []
    train_images = files["train"][0]
    existing_stems = {key for split in SPLITS for key in files[split][0]}
    for key, path in sorted(train_images.items()):
        classes = {box[0] for box in ann["train"][key]}
        if flower in classes:
            category, copies = "hoa_dua", flower_copies
        elif young in classes:
            category, copies = "dua_non", young_copies
        else:
            continue
        for variant in range(1, copies + 1):
            name = f"aug_{path.stem}_{'f' if category == 'hoa_dua' else 'y'}{variant:02d}"
            if name.casefold() in existing_stems:
                raise FileExistsError(f"Augmented stem overlaps source: {name}")
            digest = hashlib.sha256(f"{seed}|{path.name}|{variant}".encode()).digest()
            plan.append({"source_key": key, "source_name": path.name,
                         "output_stem": name, "category": category, "variant": variant,
                         "image_seed": int.from_bytes(digest[:8], "big")})
            existing_stems.add(name.casefold())
    return plan


def bbox_transform(boxes: list[tuple], width: int, height: int, degrees: float,
                   scale: float, hflip: bool) -> tuple[list[tuple], bool]:
    """Axis-aligned envelope of a transformed original YOLO bbox.

    Reject an affine choice if any corner exits the canvas, so NO box is
    silently dropped or clipped for these augmentation operations.
    """
    theta = math.radians(degrees)
    co, si = math.cos(theta), math.sin(theta)
    cx, cy = width / 2, height / 2
    output = []
    for cid, bx, by, bw, bh in boxes:
        x0, x1 = (bx - bw / 2) * width, (bx + bw / 2) * width
        y0, y1 = (by - bh / 2) * height, (by + bh / 2) * height
        corners = []
        for px in (x0, x1):
            for py in (y0, y1):
                rx = cx + scale * (co * (px - cx) + si * (py - cy))
                ry = cy + scale * (-si * (px - cx) + co * (py - cy))
                corners.append((rx, ry))
        xlo = min(p[0] for p in corners)
        xhi = max(p[0] for p in corners)
        ylo = min(p[1] for p in corners)
        yhi = max(p[1] for p in corners)
        if xlo < -1e-6 or ylo < -1e-6 or xhi > width + 1e-6 or yhi > height + 1e-6:
            return [], False
        xlo, xhi = max(0., xlo), min(float(width), xhi)
        ylo, yhi = max(0., ylo), min(float(height), yhi)
        if hflip:
            xlo, xhi = width - xhi, width - xlo
        if xhi - xlo < 1e-8 or yhi - ylo < 1e-8:
            return [], False
        output.append((cid, (xlo + xhi) / (2 * width), (ylo + yhi) / (2 * height),
                       (xhi - xlo) / width, (yhi - ylo) / height))
    return output, True


def augment(im: Image.Image, boxes: list[tuple], record: dict) -> tuple[Image.Image, list[tuple], dict]:
    rng = random.Random(record["image_seed"])
    variant = record["variant"]
    # Each category gets meaningful diversity, without vertical flipping,
    # artificial blur, noise, aggressive crop, or mosaic.
    flip = (variant % 2 == 1) if record["category"] == "hoa_dua" else rng.random() < 0.5
    requested_angle = (rng.choice((-1., 1.)) * rng.uniform(3., 8.)
                       if variant % 3 != 1 else 0.)
    requested_scale = rng.uniform(1.00, 1.06) if variant % 3 == 0 else 1.0
    changed_boxes, valid = bbox_transform(boxes, im.width, im.height,
                                          requested_angle, requested_scale, flip)
    fallback = "none"
    if not valid:
        # Bboxes touching an edge must remain labeled; no automatic deletion.
        fallback = "geometry_rejected_to_preserve_all_bbox"
        angle, scale = 0., 1.
        changed_boxes, valid = bbox_transform(boxes, im.width, im.height, angle, scale, flip)
        if not valid:
            raise ValueError(f"Original box invalid even without rotation: {record['source_name']}")
    else:
        angle, scale = requested_angle, requested_scale

    if abs(angle) > 1e-9 or abs(scale - 1.) > 1e-9:
        theta = math.radians(angle)
        co, si = math.cos(theta), math.sin(theta)
        center_x, center_y = im.width / 2, im.height / 2
        a, b = co / scale, -si / scale
        d, e = si / scale, co / scale
        c = center_x - a * center_x - b * center_y
        f = center_y - d * center_x - e * center_y
        # Neutral background is limited to narrow corner regions (rotation).
        background = tuple(int(v) for v in im.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))[:3])
        im = im.transform(im.size, Image.Transform.AFFINE, (a, b, c, d, e, f),
                          resample=Image.Resampling.BICUBIC, fillcolor=background)
    if flip:
        im = ImageOps.mirror(im)

    brightness = rng.uniform(0.88, 1.12)
    contrast = rng.uniform(0.90, 1.10)
    saturation = rng.uniform(0.90, 1.10)
    im = ImageEnhance.Brightness(im).enhance(brightness)
    im = ImageEnhance.Contrast(im).enhance(contrast)
    im = ImageEnhance.Color(im).enhance(saturation)
    metadata = {"flip_lr": int(flip), "rotation_deg": round(angle, 3),
                "zoom_scale": round(scale, 4), "brightness": round(brightness, 4),
                "contrast": round(contrast, 4), "saturation": round(saturation, 4),
                "fallback": fallback}
    return im, changed_boxes, metadata


def labeled_preview(im: Image.Image, boxes: list[tuple], title: str,
                    nc: int) -> Image.Image:
    width, height = 590, 385
    view = ImageOps.contain(im.copy(), (width - 24, height - 55))
    result = Image.new("RGB", (width, height), (246, 247, 250))
    off_x = (width - view.width) // 2
    off_y = 27 + (height - 55 - view.height) // 2
    result.paste(view, (off_x, off_y))
    draw = ImageDraw.Draw(result)
    draw.text((12, 7), title[:80], fill=(25, 31, 44))
    colors = [(29, 148, 120), (240, 146, 35), (145, 65, 230)]
    for cid, x, y, bw, bh in boxes:
        clr = colors[cid % len(colors)] if nc else (200, 30, 80)
        x0 = off_x + (x - bw / 2) * view.width
        x1 = off_x + (x + bw / 2) * view.width
        y0 = off_y + (y - bh / 2) * view.height
        y1 = off_y + (y + bh / 2) * view.height
        draw.rectangle((x0, y0, x1, y1), outline=clr, width=3)
        draw.text((x0 + 1, max(off_y, y0 - 13)), str(cid), fill=clr)
    return result


def save_figures(report: Path, before: dict, after: dict, names: list[str],
                 comparisons: list[tuple[Image.Image, Image.Image]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figs = report / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    axes[0].bar(x - .19, [before["train"]["class_boxes"][i] for i in x], .38,
                label="Before", color="#588e96")
    axes[0].bar(x + .19, [after["train"]["class_boxes"][i] for i in x], .38,
                label="After", color="#e3a441")
    axes[0].set_xticks(x, names, rotation=15)
    axes[0].set_title("TRAIN bboxes (class-aware augmentation)")
    axes[0].legend()
    axes[1].bar(["Train before", "Train after", "Val", "Test"],
                [before["train"]["images"], after["train"]["images"],
                 before["val"]["images"], before["test"]["images"]],
                color=["#588e96", "#e3a441", "#8c92b0", "#8c92b0"])
    axes[1].set_title("Image counts (VAL and TEST unchanged)")
    fig.savefig(figs / "class_distribution_before_after.png", dpi=160, facecolor="white")
    plt.close(fig)

    count = min(len(comparisons), 6)
    if count:
        sheet = Image.new("RGB", (2 * 590, count * 385), "white")
        for row, (src, dst) in enumerate(comparisons[:count]):
            sheet.paste(src, (0, row * 385))
            sheet.paste(dst, (590, row * 385))
        sheet.save(figs / "augmentation_examples.png")


def run(args: argparse.Namespace) -> tuple[dict, Path]:
    source = args.source
    destination = args.output
    if source.resolve() == destination.resolve():
        raise ValueError("--source and --output must differ. Never overwrite B5/B6.")
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}. Use a NEW --output.")
    if args.flower_copies < 0 or args.young_copies < 0:
        raise ValueError("Copy counts must be nonnegative")
    names = class_names(source / "data.yaml")
    for name in CLASSES_TO_AUGMENT:
        if names.count(name) != 1:
            raise ValueError(f"Class '{name}' missing/ambiguous in {source/'data.yaml'}: {names}")
    flower, young = names.index("hoa_dua"), names.index("dua_non")
    files, originals = inspect_split(source, len(names))
    before = summary(originals, len(names))
    plan = make_plan(files, originals, flower, young,
                     args.flower_copies, args.young_copies, args.seed)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report = args.report_root / f"07_augmentation_{'preview_' if args.dry_run else ''}{stamp}"
    if report.exists():
        raise FileExistsError(report)

    # Dry-run evaluates ALL candidate bboxes too, without creating a dataset.
    updated = {s: dict(originals[s]) for s in SPLITS}
    log = []
    comparisons: list[tuple[Image.Image, Image.Image]] = []
    # A preview should contain examples of BOTH rare classes, if available.
    preview_quota = {"hoa_dua": 4, "dua_non": 2}
    try:
        if args.apply:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temp_dir = tempfile.TemporaryDirectory(prefix="B7_STAGING_", dir=destination.parent)
            staging = Path(temp_dir.name) / "dataset"
            staging.mkdir()
            try:
                for split in SPLITS:
                    for part in ("images", "labels"):
                        (staging / split / part).mkdir(parents=True)
                    for kind, folder in (("images", files[split][0]), ("labels", files[split][1])):
                        for path in folder.values():
                            target = staging / split / kind / path.name
                            shutil.copy2(path, target)
                            # Original bytes, including VAL/TEST, must be IDENTICAL.
                            if file_hash(path) != file_hash(target):
                                raise IOError(f"Original file checksum mismatch: {path}")
            except BaseException:
                temp_dir.cleanup()
                raise
        else:
            temp_dir = None
            staging = None

        for record in plan:
            key = record["source_key"]
            source_image = files["train"][0][key]
            source_boxes = originals["train"][key]
            with Image.open(source_image) as picture:
                if picture.getexif().get(274, 1) not in (1, None):
                    raise ValueError(f"EXIF orientation not normalized: {source_image}")
                original_image = picture.convert("RGB")
            augmented, new_boxes, params = augment(original_image, source_boxes, record)
            if len(new_boxes) != len(source_boxes):
                raise RuntimeError(f"Bbox count changed for {source_image.name}")
            output_key = record["output_stem"].casefold()
            updated["train"][output_key] = new_boxes
            if args.apply:
                assert staging is not None
                dest_image = staging / "train" / "images" / (record["output_stem"] + ".jpg")
                dest_label = staging / "train" / "labels" / (record["output_stem"] + ".txt")
                augmented.save(dest_image, format="JPEG", quality=95, subsampling=0)
                write_boxes(dest_label, new_boxes)
                roundtrip = read_boxes(dest_label, len(names))
                if len(roundtrip) != len(source_boxes):
                    raise RuntimeError(f"Bad saved labels: {dest_label}")
                with Image.open(dest_image) as check_image:
                    check_image.verify()
            hist = Counter(b[0] for b in new_boxes)
            src_hist = Counter(b[0] for b in source_boxes)
            log.append({
                "source_image": source_image.name,
                "new_image": record["output_stem"] + ".jpg",
                "new_label": record["output_stem"] + ".txt",
                "target_class": record["category"],
                "variant": record["variant"],
                "random_seed": record["image_seed"],
                "bbox_before": len(source_boxes),
                "bbox_after": len(new_boxes),
                "bbox_dropped": 0,
                "bbox_by_class_before": json.dumps({names[i]: v for i, v in sorted(src_hist.items())}, ensure_ascii=False),
                "bbox_by_class_after": json.dumps({names[i]: v for i, v in sorted(hist.items())}, ensure_ascii=False),
                "reason": ("Underrepresented coconut flower class" if record["category"] == "hoa_dua"
                           else "Additional variation for young coconuts without flowers"),
                **params,
            })
            if preview_quota[record["category"]] > 0:
                preview_quota[record["category"]] -= 1
                comparisons.append((
                    labeled_preview(original_image, source_boxes,
                                    f"ORIGINAL: {source_image.name[:50]}", len(names)),
                    labeled_preview(augmented, new_boxes,
                                    f"B7: {record['category']} / variant {record['variant']}", len(names)),
                ))

        after = summary(updated, len(names))
        for split in ("val", "test"):
            if before[split] != after[split]:
                raise AssertionError(f"{split} was changed by augmentation")
        if after["train"]["images"] != before["train"]["images"] + len(plan):
            raise AssertionError("Generated TRAIN image count mismatch")
        if after["train"]["boxes"] != before["train"]["boxes"] + sum(r["bbox_after"] for r in log):
            raise AssertionError("Generated TRAIN bbox count mismatch")

        # Write audit to a separate report directory. All files are generated
        # whether this is a dry-run preview or an actual apply.
        report.mkdir(parents=True, exist_ok=False)
        save_csv(report / "augmentation_log.csv", [
            "source_image", "new_image", "new_label", "target_class", "variant",
            "random_seed", "bbox_before", "bbox_after", "bbox_dropped",
            "bbox_by_class_before", "bbox_by_class_after", "reason", "flip_lr",
            "rotation_deg", "zoom_scale", "brightness", "contrast", "saturation", "fallback",
        ], log)
        rows = []
        split_rows = []
        for split in SPLITS:
            old, new = before[split], after[split]
            split_rows.append({"split": split, "images_before": old["images"],
                               "images_after": new["images"], "boxes_before": old["boxes"],
                               "boxes_after": new["boxes"], "generated_images": new["images"] - old["images"]})
            for cid, name in enumerate(names):
                rows.append({"split": split, "class_id": cid, "class_name": name,
                             "boxes_before": old["class_boxes"][cid],
                             "boxes_after": new["class_boxes"][cid],
                             "images_with_class_before": old["class_images"][cid],
                             "images_with_class_after": new["class_images"][cid],
                             "boxes_added": new["class_boxes"][cid] - old["class_boxes"][cid]})
        save_csv(report / "split_summary_before_after.csv", list(split_rows[0]), split_rows)
        save_csv(report / "class_before_after.csv", list(rows[0]), rows)
        save_figures(report, before, after, names, comparisons)
        outcome = {
            "status": "PASS", "mode": "APPLY" if args.apply else "DRY_RUN",
            "source": str(source.resolve()), "output": str(destination.resolve()) if args.apply else None,
            "report": str(report.resolve()), "seed": args.seed,
            "flower_copies_per_qualifying_train_image": args.flower_copies,
            "young_copies_per_qualifying_train_image_without_flowers": args.young_copies,
            "augmented_images": len(plan), "augmented_flower_images": sum(r["category"] == "hoa_dua" for r in plan),
            "augmented_young_images": sum(r["category"] == "dua_non" for r in plan),
            "before": before, "after": after,
            "bbox_dropped": 0, "bbox_change_due_to_geometry_only": False,
            "notes": ["Only TRAIN is augmented", "VAL/TEST copy remains byte-identical",
                      "Original B5/B6 and RAW are not modified",
                      "If YOLO training uses default online augmentation, reduce it to avoid over-augmentation"],
        }
        (report / "validation.json").write_text(json.dumps(outcome, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.apply:
            assert staging is not None and temp_dir is not None
            names_yaml = ", ".join(repr(n) for n in names)
            (staging / "data.yaml").write_text(
                f"path: '{destination.resolve().as_posix()}'\n"
                "train: train/images\nval: val/images\ntest: test/images\n"
                f"nc: {len(names)}\nnames: [{names_yaml}]\n", encoding="utf-8")
            # Complete audit from files on disk, not only the predicted counts.
            disk_files, disk_boxes = inspect_split(staging, len(names))
            if summary(disk_boxes, len(names)) != after:
                raise RuntimeError("Saved dataset fails B7 re-audit")
            if any(len(disk_files[s][0]) != after[s]["images"] for s in SPLITS):
                raise RuntimeError("Generated image-file counts fail B7 re-audit")
            if destination.exists():
                raise FileExistsError(destination)
            staging.rename(destination)
        return outcome, report
    finally:
        # Temp directory contains only copies/new outputs for this B7 run.
        if "temp_dir" in locals() and temp_dir is not None:
            temp_dir.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Audit and save preview reports only (default)")
    mode.add_argument("--apply", action="store_true", help="Create independent augmented split dataset")
    parser.add_argument("--source", type=Path, default=Path("data/detection/processed/dataset_split"))
    parser.add_argument("--output", type=Path, default=Path("data/detection/processed/dataset_split_augmented"))
    parser.add_argument("--report-root", type=Path, default=Path("reports/data_processing"))
    parser.add_argument("--flower-copies", type=int, default=3)
    parser.add_argument("--young-copies", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outcome, report = run(args)
    print("\n=== B7 TRAIN AUGMENTATION: PASSED ===")
    print("Mode:", outcome["mode"])
    print(f"Generated TRAIN images: {outcome['augmented_images']} "
          f"(flower: {outcome['augmented_flower_images']}, young: {outcome['augmented_young_images']})")
    for split in SPLITS:
        old = outcome["before"][split]
        new = outcome["after"][split]
        print(f"{split.upper():5s}: images {old['images']} -> {new['images']} | boxes {old['boxes']} -> {new['boxes']}")
        print("       " + " | ".join(
            f"{name}: {old['class_boxes'][cid]} -> {new['class_boxes'][cid]}"
            for cid, name in enumerate(class_names(args.source / "data.yaml"))))
    print("Generated bbox dropped: 0")
    print("DATASET:", outcome["output"] if args.apply else "not created (DRY-RUN)")
    print("CSV + PNG + JSON:", report.resolve())
    print("RAW, B4 data_clean, B5/B6 dataset_split: UNCHANGED")


if __name__ == "__main__":
    main()
