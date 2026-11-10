"""B7 - Reviewable, minority-class-prioritized TRAIN-only augmentation.

Put this file at scripts/detection/step07_augment_train.py in your project.

Preview: python -m scripts.detection.step07_augment_train --dry-run
Apply:   python -m scripts.detection.step07_augment_train --apply

Only TRAIN images are augmented. Originals and VAL/TEST are copied unchanged.
All generated YOLO boxes undergo the same geometric transformations as images.
Priority: images with hoa_dua, then images with dua_non (without hoa_dua).
All flower images qualify, even when mature or young coconuts co-occur.
Young images qualify when mature boxes are absent or extremely few.
Mature-only images are never selected. All co-occurring boxes remain labeled.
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
FLOWER_VARIANT_METHODS = (
    "mirror_color", "mild_rotation", "exposure_variation",
    "mild_zoom", "mirror_rotation", "color_temperature_gamma",
)
AUGMENTATION_METHODS = {
    "method": "class-prioritized whole-image offline augmentation",
    "selection_priority": ["hoa_dua", "dua_non"],
    "flower_priority_rule": "If TRAIN image contains hoa_dua, generate flower_copies variants irrespective of other classes",
    "young_priority_rule": "Otherwise, choose TRAIN image containing dua_non only if mature bbox count is at most --young-max-mature-boxes",
    "mature_only_rule": "TRAIN image with only dua_can_thu_hoach generates zero variants",
    "multi_class_rule": "Keep and transform every original bbox, including mature coconuts co-occurring with target classes",
    "flower_variant_methods": list(FLOWER_VARIANT_METHODS),
    "operations": {
        "horizontal_flip": "Applied to mirror_color and mirror_rotation variations",
        "rotation_degrees": "3..8 degrees random sign for rotation variations; skipped if any bbox leaves image",
        "zoom_scale": "1.02..1.07 for mild_zoom; skipped if any bbox leaves image",
        "brightness_factor": [0.82, 1.18],
        "contrast_factor": [0.86, 1.14],
        "saturation_factor": [0.86, 1.14],
        "color_temperature_rgb_gain": "Mild warm/cool R/B channel adjustment",
        "gamma": [0.90, 1.10],
        "sharpness": [0.90, 1.12],
    },
    "not_used": ["vertical flip", "mosaic", "copy-paste", "synthetic blur", "synthetic noise", "random crop"],
    "geometry_fallback": "If any bbox would exit canvas, use no rotation and no zoom; still apply flip and color adjustments",
    "annotation_guarantee": "Every box retained; class ids unchanged; transforms synchronized with entire image",
    "scope": "TRAIN generated samples only; original TRAIN and entire VAL/TEST copied byte-identically",
    "randomness": "Deterministic per source image and variant using --seed",
}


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


def select_source(boxes: list[tuple], flower: int, young: int, mature: int,
                  flower_copies: int, young_copies: int,
                  young_max_mature_boxes: int) -> tuple[str, int, str]:
    """Flower always wins; young selection minimizes mature co-occurrence."""
    counts = Counter(b[0] for b in boxes)
    if counts[flower]:
        return "hoa_dua", flower_copies, "SELECT_FLOWER_ANY_CLASS_MIX"
    if counts[young] and counts[mature] <= young_max_mature_boxes:
        return "dua_non", young_copies, "SELECT_YOUNG_FEW_MATURE"
    if counts[young]:
        return "none", 0, "SKIP_YOUNG_TOO_MANY_MATURE"
    return "none", 0, "SKIP_NO_FLOWER_OR_YOUNG"


def make_plan(files: dict, ann: dict, flower: int, young: int, mature: int,
              flower_copies: int, young_copies: int,
              young_max_mature_boxes: int, seed: int) -> list[dict]:
    plan: list[dict] = []
    train_images = files["train"][0]
    existing_stems = {key for split in SPLITS for key in files[split][0]}
    for key, path in sorted(train_images.items()):
        category, copies, _ = select_source(
            ann["train"][key], flower, young, mature, flower_copies,
            young_copies, young_max_mature_boxes)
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


def build_source_selection(files: dict, ann: dict, names: list[str], flower: int,
                           young: int, mature: int, flower_copies: int,
                           young_copies: int, young_max_mature_boxes: int) -> list[dict]:
    """Explain the decision for *every* TRAIN source image, even if not augmented."""
    rows = []
    for key, path in sorted(files["train"][0].items()):
        boxes = ann["train"][key]
        counts = Counter(b[0] for b in boxes)
        has_flower = flower in counts
        has_young = young in counts
        target, copies, decision = select_source(
            boxes, flower, young, mature, flower_copies,
            young_copies, young_max_mature_boxes)
        rows.append({
            "source_image": path.name,
            "decision": decision,
            "target_class": target,
            "generated_variants": copies,
            "has_flower": int(has_flower),
            "has_young": int(has_young),
            "has_mature": int(bool(counts[mature])),
            "mature_bbox_count": counts[mature],
            "original_bbox_total": len(boxes),
            "class_bbox_counts": json.dumps({names[i]: counts[i] for i in range(len(names))}, ensure_ascii=False),
            "reason": (
                "Priority 1: flower present; accept any co-occurring classes" if has_flower else
                f"Priority 2: young present with {counts[mature]} mature boxes within allowed {young_max_mature_boxes}"
                if decision == "SELECT_YOUNG_FEW_MATURE" else
                f"Young present but {counts[mature]} mature boxes exceed allowed {young_max_mature_boxes}"
                if has_young else
                "No flower or young class: no augmentation"
            ),
        })
    return rows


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
    # Each flower image receives a set of complementary, mild transformations.
    # A qualifying young image receives reproducible method(s) drawn from it.
    method_index = ((variant - 1) % len(FLOWER_VARIANT_METHODS)
                    if record["category"] == "hoa_dua"
                    else (record["image_seed"] + variant - 1) % len(FLOWER_VARIANT_METHODS))
    method = FLOWER_VARIANT_METHODS[method_index]
    flip = method in {"mirror_color", "mirror_rotation"}
    requested_angle = (rng.choice((-1., 1.)) * rng.uniform(3., 8.)
                       if method in {"mild_rotation", "mirror_rotation"} else 0.)
    requested_scale = rng.uniform(1.02, 1.07) if method == "mild_zoom" else 1.0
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

    brightness = rng.uniform(0.82, 1.18) if method == "exposure_variation" else rng.uniform(0.94, 1.06)
    contrast = rng.uniform(0.86, 1.14) if method == "exposure_variation" else rng.uniform(0.94, 1.06)
    saturation = rng.uniform(0.86, 1.14) if method in {"mirror_color", "color_temperature_gamma"} else rng.uniform(0.94, 1.06)
    im = ImageEnhance.Brightness(im).enhance(brightness)
    im = ImageEnhance.Contrast(im).enhance(contrast)
    im = ImageEnhance.Color(im).enhance(saturation)

    gamma, sharpness, rb_gain = 1.0, 1.0, 1.0
    if method == "color_temperature_gamma":
        rb_gain = rng.choice((-1., 1.)) * rng.uniform(0.04, 0.10) + 1.0
        r, g, b = im.split()
        r = r.point([min(255, int(v * rb_gain + .5)) for v in range(256)])
        b = b.point([min(255, int(v * (2.0 - rb_gain) + .5)) for v in range(256)])
        im = Image.merge("RGB", (r, g, b))
        gamma = rng.uniform(0.90, 1.10)
        lut = [min(255, int(255 * ((v / 255) ** gamma) + .5)) for v in range(256)]
        im = im.point(lut * 3)
        sharpness = rng.uniform(0.90, 1.12)
        im = ImageEnhance.Sharpness(im).enhance(sharpness)
    metadata = {"augmentation_method": method,
                "flip_lr": int(flip), "rotation_deg": round(angle, 3),
                "zoom_scale": round(scale, 4), "brightness": round(brightness, 4),
                "contrast": round(contrast, 4), "saturation": round(saturation, 4),
                "temperature_red_gain": round(rb_gain, 4),
                "gamma": round(gamma, 4), "sharpness": round(sharpness, 4),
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

    count = min(len(comparisons), 8)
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
    if args.young_max_mature_boxes < 0:
        raise ValueError("--young-max-mature-boxes must be nonnegative")
    names = class_names(source / "data.yaml")
    for name in CLASSES_TO_AUGMENT:
        if names.count(name) != 1:
            raise ValueError(f"Class '{name}' missing/ambiguous in {source/'data.yaml'}: {names}")
    if names.count("dua_can_thu_hoach") != 1:
        raise ValueError("Mature coconut class must be defined exactly once")
    flower, young, mature = (names.index(name) for name in
                             ("hoa_dua", "dua_non", "dua_can_thu_hoach"))
    files, originals = inspect_split(source, len(names))
    before = summary(originals, len(names))
    plan = make_plan(files, originals, flower, young, mature,
                     args.flower_copies, args.young_copies,
                     args.young_max_mature_boxes, args.seed)
    selection = build_source_selection(files, originals, names, flower, young,
                                      mature, args.flower_copies, args.young_copies,
                                      args.young_max_mature_boxes)
    if sum(row["generated_variants"] for row in selection) != len(plan):
        raise AssertionError("Image-selection manifest does not match augmentation plan")
    if any(row["generated_variants"] and not (row["has_flower"] or row["has_young"])
           for row in selection):
        raise AssertionError("Mature-only or empty image was selected for augmentation")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report = args.report_root / f"07_augmentation_{'preview_' if args.dry_run else ''}{stamp}"
    if report.exists():
        raise FileExistsError(report)

    # Dry-run evaluates ALL candidate bboxes too, without creating a dataset.
    updated = {s: dict(originals[s]) for s in SPLITS}
    log = []
    comparisons: list[tuple[Image.Image, Image.Image]] = []
    # A preview should contain examples of BOTH rare classes, if available.
    preview_quota = {"hoa_dua": 6, "dua_non": 2}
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
                                    f"B7: {record['category']} / {params['augmentation_method']}", len(names)),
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
            "bbox_by_class_before", "bbox_by_class_after", "reason", "augmentation_method",
            "flip_lr", "rotation_deg", "zoom_scale", "brightness", "contrast",
            "saturation", "temperature_red_gain", "gamma", "sharpness", "fallback",
        ], log)
        save_csv(report / "source_selection.csv", [
            "source_image", "decision", "target_class", "generated_variants",
            "has_flower", "has_young", "has_mature", "mature_bbox_count", "original_bbox_total",
            "class_bbox_counts", "reason",
        ], selection)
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
        selection_counts = Counter(row["decision"] for row in selection)
        variant_counts = Counter(row["augmentation_method"] for row in log)
        generated_boxes = Counter()
        for entry in log:
            generated_boxes.update(json.loads(entry["bbox_by_class_after"]))
        selection_summary = [{
            "decision": decision,
            "source_train_images": selection_counts[decision],
            "new_images": sum(r["generated_variants"] for r in selection if r["decision"] == decision),
            "co_occurring_mature_source_images": sum(
                r["has_mature"] for r in selection if r["decision"] == decision
            ),
        } for decision in ("SELECT_FLOWER_ANY_CLASS_MIX", "SELECT_YOUNG_FEW_MATURE",
                           "SKIP_YOUNG_TOO_MANY_MATURE", "SKIP_NO_FLOWER_OR_YOUNG")]
        save_csv(report / "selection_summary.csv", list(selection_summary[0]), selection_summary)
        method_rows = [{"augmentation_method": name, "generated_images": variant_counts[name]}
                       for name in FLOWER_VARIANT_METHODS]
        save_csv(report / "augmentation_method_counts.csv", list(method_rows[0]), method_rows)
        (report / "augmentation_methods.json").write_text(
            json.dumps({**AUGMENTATION_METHODS, "flower_copies": args.flower_copies,
                        "young_copies": args.young_copies,
                        "young_max_mature_boxes": args.young_max_mature_boxes,
                        "seed": args.seed},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        (report / "HOW_TO_REVIEW_B7.txt").write_text(
            "STEP 7 - PHUONG PHAP AUGMENTATION VA SO LIEU KIEM CHUNG\n"
            "1. Chon TAT CA anh TRAIN co hoa_dua, bat ke dong xuat hien dua_non hay dua_can_thu_hoach.\n"
            f"2. Neu khong co hoa_dua: chi chon anh co dua_non va toi da {args.young_max_mature_boxes} bbox dua_can_thu_hoach.\n"
            "3. Anh chi co dua_can_thu_hoach khong duoc augment. Anh nhieu class van giu moi bbox goc.\n"
            "4. Phuong phap: class-prioritized WHOLE-IMAGE OFFLINE augmentation; khong phai copy-paste.\n"
            "5. Moi anh hoa duoc sinh nhieu bien the khac nhau: flip; rotation; exposure; zoom; "
            "flip+rotation; mau am/lanh+gamma+sharpness.\n"
            "6. Cac khoang gia tri phep bien doi duoc ghi ro trong augmentation_methods.json "
            "va tung anh trong augmentation_log.csv.\n"
            "7. Neu xoay/zoom lam bbox ra ngoai anh thi bo xoay/zoom; KHONG xoa bbox.\n"
            "8. TRAIN goc, VAL va TEST khong bi thay doi; chi tao bien the moi trong TRAIN.\n"
            "9. source_selection.csv: moi anh TRAIN duoc chon/bo qua va ly do.\n"
            "10. selection_summary.csv: tong anh nguon va so anh sinh them theo quy tac.\n"
            "11. augmentation_log.csv: tung anh moi va thong so bien doi, bbox class truoc/sau.\n"
            "12. class_before_after.csv, split_summary_before_after.csv va augmentation_method_counts.csv: "
            "so lieu truoc-sau va thong ke phuong phap.\n"
            "13. figures/augmentation_examples.png: xem TRUC QUAN bbox truoc va sau.\n"
            "14. augmentation_methods.json va validation.json: tham so va ket qua kiem thu.\n",
            encoding="utf-8")
        save_figures(report, before, after, names, comparisons)
        outcome = {
            "status": "PASS", "mode": "APPLY" if args.apply else "DRY_RUN",
            "source": str(source.resolve()), "output": str(destination.resolve()) if args.apply else None,
            "report": str(report.resolve()), "seed": args.seed,
            "flower_copies_per_qualifying_train_image": args.flower_copies,
            "young_copies_per_qualifying_train_image_without_flowers": args.young_copies,
            "young_max_mature_boxes": args.young_max_mature_boxes,
            "augmented_images": len(plan), "augmented_flower_images": sum(r["category"] == "hoa_dua" for r in plan),
            "augmented_young_images": sum(r["category"] == "dua_non" for r in plan),
            "selection_summary": selection_summary,
            "selection_source_images_with_mature_cooccurrence": sum(
                r["has_mature"] for r in selection if r["generated_variants"] > 0),
            "mature_only_selected_images": 0,
            "generated_bbox_by_class": dict(generated_boxes),
            "generated_images_by_method": dict(variant_counts),
            "augmentation_method": AUGMENTATION_METHODS["method"],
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
    parser.add_argument("--flower-copies", type=int, default=6)
    parser.add_argument("--young-copies", type=int, default=1)
    parser.add_argument("--young-max-mature-boxes", type=int, default=1,
                        help="Maximum mature bboxes in a young-priority image; flower-priority ignores this")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outcome, report = run(args)
    print("\n=== B7 TRAIN AUGMENTATION: PASSED ===")
    print("Mode:", outcome["mode"])
    print(f"Generated TRAIN images: {outcome['augmented_images']} "
          f"(flower: {outcome['augmented_flower_images']}, young: {outcome['augmented_young_images']})")
    print("Augmentation method:", outcome["augmentation_method"])
    for item in outcome["selection_summary"]:
        print(f"Source selection {item['decision']}: {item['source_train_images']} TRAIN images, "
              f"{item['new_images']} variants, "
              f"{item['co_occurring_mature_source_images']} images also contain mature")
    print("Mature-only source images selected:", outcome["mature_only_selected_images"])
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
