"""B11 - Classification TRAIN-only offline augmentation after B10 visual cleanup.

Copy to scripts/classification/step11_augment_classification_train.py.

    python -m scripts.classification.step11_augment_classification_train --dry-run
    python -m scripts.classification.step11_augment_classification_train --apply

Requires Pillow + matplotlib. Never overwrites the source Classification data.
Original TRAIN images are copied byte-for-byte; only cropped young/flower images
receive augmentation. Validation and test are copied byte-for-byte without aug.

Default: 8 distinct variations per coconut_flower TRAIN crop, one per young_coconut
TRAIN crop, zero per mature_coconut. Adjust with --flower-variants and
--young-variants if desired. These are examples derived from the same originals,
not new independent images; they do not replace collecting additional samples.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps


SPLITS = ("train", "val", "test")
CLASSES = ("mature_coconut", "young_coconut", "coconut_flower")
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
METHODS = (
    "horizontal_flip",
    "rotation_minus_8",
    "rotation_plus_8",
    "subtle_darker_contrast",
    "subtle_brighter_saturation",
    "flip_rotation_minus_6",
    "mild_center_zoom",
    "flip_zoom_brightness",
)


def scan_dataset(root: Path) -> dict[str, dict[str, list[Path]]]:
    if not root.is_dir():
        raise FileNotFoundError(f"B10-reviewed Classification dataset missing: {root}")
    result = {}
    for split in SPLITS:
        result[split] = {}
        for cls in CLASSES:
            folder = root / split / cls
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing split/class: {folder}")
            files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS),
                           key=lambda p: p.name.casefold())
            if len({p.name.casefold() for p in files}) != len(files):
                raise ValueError(f"Duplicate case-insensitive image names: {folder}")
            result[split][cls] = files
    return result


def stable_variant_seed(filename: str) -> int:
    return int.from_bytes(hashlib.blake2b(filename.encode("utf-8"), digest_size=4).digest(), "big")


def variant_methods(cls: str, filename: str, flower_variants: int,
                    young_variants: int) -> list[str]:
    if cls == "mature_coconut":
        return []
    count = flower_variants if cls == "coconut_flower" else young_variants
    shift = 0 if cls == "coconut_flower" else stable_variant_seed(filename) % len(METHODS)
    return [METHODS[(shift + i) % len(METHODS)] for i in range(count)]


def rotate(im: Image.Image, degrees: float) -> Image.Image:
    return im.rotate(degrees, resample=Image.Resampling.BICUBIC,
                     expand=False, fillcolor=(114, 114, 114))


def center_zoom(im: Image.Image, factor: float) -> Image.Image:
    width, height = im.size
    new_w = max(2, round(width / factor))
    new_h = max(2, round(height / factor))
    left = (width - new_w) // 2
    top = (height - new_h) // 2
    return im.crop((left, top, left + new_w, top + new_h)).resize(
        (width, height), Image.Resampling.LANCZOS)


def augment(im: Image.Image, method: str) -> Image.Image:
    """Conservative transformations; avoid strong hue shifts changing maturity cues."""
    if method == "horizontal_flip":
        return ImageOps.mirror(im)
    if method == "rotation_minus_8":
        return rotate(im, -8)
    if method == "rotation_plus_8":
        return rotate(im, +8)
    if method == "subtle_darker_contrast":
        return ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(.90)).enhance(1.06)
    if method == "subtle_brighter_saturation":
        return ImageEnhance.Color(ImageEnhance.Brightness(im).enhance(1.10)).enhance(1.05)
    if method == "flip_rotation_minus_6":
        return rotate(ImageOps.mirror(im), -6)
    if method == "mild_center_zoom":
        return center_zoom(im, 1.06)
    if method == "flip_zoom_brightness":
        return ImageEnhance.Brightness(center_zoom(ImageOps.mirror(im), 1.08)).enhance(1.05)
    raise ValueError(f"Unknown augmentation method {method}")


def plan_aug(source_index: dict, flower_variants: int, young_variants: int) -> tuple[list[dict], dict, dict, dict]:
    log = []
    before = {s: {c: len(source_index[s][c]) for c in CLASSES} for s in SPLITS}
    after = {s: dict(before[s]) for s in SPLITS}
    methods = Counter()
    existing_names = {c: {p.name.casefold() for p in source_index["train"][c]} for c in CLASSES}
    for cls in CLASSES:
        for src in source_index["train"][cls]:
            for n, method in enumerate(variant_methods(cls, src.name, flower_variants, young_variants), 1):
                new_name = f"{src.stem}__b11_aug_{n:02d}.jpg"
                if new_name.casefold() in existing_names[cls]:
                    raise ValueError(f"Augmented filename collides with source: {cls}/{new_name}")
                existing_names[cls].add(new_name.casefold())
                log.append({"split": "train", "class_name": cls, "source_file": src.name,
                            "generated_file": new_name, "variant_number": n, "method": method,
                            "source_path": str(src)})
                after["train"][cls] += 1
                methods[method] += 1
    return log, before, after, dict(methods)


def csv_write(path: Path, columns: list[str], records: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def make_figures(report: Path, before: dict, after: dict, samples: list[tuple]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = report / "figures"
    folder.mkdir()
    labels = [s.upper() + "\n" + c.replace("_", " ") for s in SPLITS for c in CLASSES]
    b = [before[s][c] for s in SPLITS for c in CLASSES]
    a = [after[s][c] for s in SPLITS for c in CLASSES]
    xs = list(range(9))
    fig, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
    ax.bar([x - .2 for x in xs], b, width=.4, label="Before B11", color="#7b9bc2")
    ax.bar([x + .2 for x in xs], a, width=.4, label="After B11", color="#1e9f77")
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_ylabel("Classification crop count")
    ax.set_title("B11 TRAIN-only augmentation: split/class before and after")
    ax.legend()
    fig.savefig(folder / "class_before_after.png", dpi=165, facecolor="white")
    plt.close(fig)

    if samples:
        from PIL import ImageDraw
        tile_w, tile_h = 350, 380
        canvas = Image.new("RGB", (tile_w * 2, tile_h * len(samples)), "white")
        for idx, (filename, method, orig, generated) in enumerate(samples):
            for col, picture in enumerate((orig, generated)):
                tile = ImageOps.contain(picture, (330, 330))
                xx = col * tile_w + (tile_w - tile.width) // 2
                yy = idx * tile_h + 12 + (330 - tile.height) // 2
                canvas.paste(tile, (xx, yy))
            ImageDraw.Draw(canvas).text((8, idx * tile_h + 344),
                                        f"Source: {filename[:35]}", fill=(20, 38, 49))
            ImageDraw.Draw(canvas).text((tile_w + 8, idx * tile_h + 344),
                                        f"B11: {method}", fill=(20, 88, 56))
        canvas.save(folder / "augmentation_examples.png")


def write_report(report: Path, args: argparse.Namespace, log: list[dict],
                 before: dict, after: dict, method_counts: dict, samples: list[tuple], applied: bool) -> None:
    report.mkdir(parents=True, exist_ok=False)
    rows = [{"split": s, "class_name": c, "before": before[s][c],
             "generated": after[s][c] - before[s][c], "after": after[s][c]}
            for s in SPLITS for c in CLASSES]
    csv_write(report / "class_before_after.csv",
              ["split", "class_name", "before", "generated", "after"], rows)
    split_rows = [{"split": s, "before": sum(before[s].values()),
                   "generated": sum(after[s].values()) - sum(before[s].values()),
                   "after": sum(after[s].values())} for s in SPLITS]
    csv_write(report / "split_before_after.csv",
              ["split", "before", "generated", "after"], split_rows)
    csv_write(report / "augmentation_log.csv",
              ["split", "class_name", "source_file", "generated_file", "variant_number",
               "method", "source_path"], log)
    csv_write(report / "augmentation_method_counts.csv", ["method", "generated_images"],
              [{"method": k, "generated_images": v} for k, v in sorted(method_counts.items())])
    summary = {"step": "B11", "mode": "APPLY" if applied else "DRY_RUN",
               "source": str(args.source), "output": str(args.output) if applied else None,
               "method": "class-prioritized offline crop augmentation; TRAIN only",
               "variants_per_flower": args.flower_variants,
               "variants_per_young": args.young_variants,
               "variants_per_mature": 0, "class_before_after": rows,
               "split_before_after": split_rows, "method_counts": method_counts,
               "generated_images": len(log), "val_test_augmented": False,
               "source_unchanged": True,
               "scientific_note": "Generated variants are correlated with originals; cannot replace independent flower samples or independent evaluation."}
    (report / "validation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (report / "augmentation_methods.json").write_text(json.dumps({
        "methods": {
            "horizontal_flip": "Mirror horizontally; no vertical flip",
            "rotation_minus_8": "Bicubic rotation -8 degrees, neutral border",
            "rotation_plus_8": "Bicubic rotation +8 degrees, neutral border",
            "subtle_darker_contrast": "Brightness 0.90 then contrast 1.06",
            "subtle_brighter_saturation": "Brightness 1.10 then saturation 1.05",
            "flip_rotation_minus_6": "Horizontal mirror, rotation -6 degrees",
            "mild_center_zoom": "1.06x center zoom (LANCZOS)",
            "flip_zoom_brightness": "Mirror, center zoom 1.08x, brightness 1.05",
        }, "notes": "No aggressive hue shifts, vertical flip, CutMix/MixUp or VAL/TEST augmentation."},
        indent=2, ensure_ascii=False), encoding="utf-8")
    (report / "HOW_TO_REVIEW_B11.txt").write_text(
        "B11 CLASSIFICATION AUGMENTATION REVIEW\n"
        "1) Review class_before_after.csv and split_before_after.csv.\n"
        "2) Review augmentation_log.csv for every generated TRAIN image.\n"
        "3) Review augmentation_methods.json + augmentation_method_counts.csv.\n"
        "4) Open figures/augmentation_examples.png to visually check shape/color.\n"
        "5) Confirm original mature_coconut is not augmented.\n"
        "6) Confirm VAL and TEST contain only byte-identical B10 originals.\n"
        "7) Augmentations do not increase the number of independent fruit/flower samples.\n"
        "8) For thesis: disclose TRAIN-only class-prioritized offline augmentation, "
        "method list, seed determinism and before/after counts.\n"
        "9) Independent VAL/TEST flower evaluation remains data-limited.\n",
        encoding="utf-8")
    make_figures(report, before, after, samples)


def run(args: argparse.Namespace) -> tuple[dict, dict, Path]:
    if args.flower_variants < 0 or args.young_variants < 0:
        raise ValueError("Variant counts must be nonnegative")
    if args.flower_variants > 8 or args.young_variants > 8:
        raise ValueError("At most 8 variants per source image; avoid repeated near-duplicates")
    source, target = args.source.resolve(), args.output.resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Output must be independent from the source dataset")
    if args.apply and target.exists():
        raise FileExistsError(f"Output already exists: {target}; select a NEW --output")

    original = scan_dataset(source)
    log, before, after, methods = plan_aug(original, args.flower_variants, args.young_variants)
    report = args.reports / ("11_classification_augmentation_" +
                             ("preview_" if not args.apply else "") +
                             datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    preview_samples = []
    # On dry-run render actual samples to let the reviewer inspect transformations.
    for cls in ("coconut_flower", "young_coconut"):
        example_log = next((r for r in log if r["class_name"] == cls), None)
        if example_log:
            with Image.open(example_log["source_path"]) as image:
                src = ImageOps.exif_transpose(image).convert("RGB")
            transformed = augment(src, example_log["method"])
            preview_samples.append((example_log["source_file"], example_log["method"],
                                    src.copy(), transformed.copy()))

    stage = None
    try:
        if args.apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=".b11_staging_", dir=target.parent))
            for split in SPLITS:
                for cls in CLASSES:
                    folder = stage / split / cls
                    folder.mkdir(parents=True, exist_ok=True)
                    for path in original[split][cls]:
                        shutil.copy2(path, folder / path.name)

            # Read each source image once even when it has many variants.
            grouped = {}
            for item in log:
                key = (item["class_name"], item["source_path"])
                grouped.setdefault(key, []).append(item)
            for (cls, source_path), entries in grouped.items():
                with Image.open(source_path) as image:
                    img = ImageOps.exif_transpose(image).convert("RGB")
                for entry in entries:
                    transformed = augment(img, entry["method"])
                    dest = stage / "train" / cls / entry["generated_file"]
                    transformed.save(dest, format="JPEG", quality=93, subsampling=0)
                    transformed.close()
                img.close()
            # Verify exact per-class count after copying/generation.
            verified = scan_dataset(stage)
            for split in SPLITS:
                for cls in CLASSES:
                    if len(verified[split][cls]) != after[split][cls]:
                        raise RuntimeError(f"Output count mismatch: {split}/{cls}")
            # The source images were copied byte-for-byte with copy2.
            (stage / "README_B11.txt").write_text(
                "B11 TRAIN-only classification augmentation.\n"
                "Mature originals unchanged, young/flower augmented separately.\n"
                "VAL and TEST contain no generated images.\n",
                encoding="utf-8")

        if args.apply:
            try:
                stage.rename(target)
                stage = None
            except PermissionError:
                # Windows Explorer/indexing sometimes blocks renaming a freshly
                # populated directory. A guarded copy fallback avoids B9's issue.
                if target.exists():
                    raise FileExistsError(f"Destination appeared during save: {target}")
                try:
                    shutil.copytree(stage, target)
                    copied = scan_dataset(target)
                    if any(len(copied[s][c]) != after[s][c] for s in SPLITS for c in CLASSES):
                        raise RuntimeError("Windows fallback copy was incomplete")
                except Exception:
                    # Created in this call only; remove an incomplete copy.
                    if target.exists():
                        shutil.rmtree(target)
                    raise
                shutil.rmtree(stage)
                stage = None
        # Do not create an official APPLY report until dataset creation succeeds.
        write_report(report, args, log, before, after, methods, preview_samples, args.apply)
        return before, after, report
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description="B11 Classification TRAIN-only augmentation")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--source", type=Path,
                        default=Path("data/classification/processed/dataset_crops_from_b5b6"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/classification/processed/dataset_classification_augmented_v1"))
    parser.add_argument("--reports", type=Path, default=Path("reports/data_processing"))
    parser.add_argument("--flower-variants", type=int, default=8)
    parser.add_argument("--young-variants", type=int, default=1)
    args = parser.parse_args()
    before, after, report = run(args)
    print("\n=== B11 CLASSIFICATION TRAIN AUGMENTATION: PASSED ===")
    print("Mode:", "APPLY" if args.apply else "DRY-RUN")
    print("Method: class-prioritized offline augmentation of individual TRAIN crops")
    print(f'Variants per TRAIN crop: flower={args.flower_variants} | young={args.young_variants} | mature=0')
    for split in SPLITS:
        b, a = sum(before[split].values()), sum(after[split].values())
        print(f'{split.upper():5}: images {b} -> {a} | generated={a-b}')
        print("       " + " | ".join(f"{c}: {before[split][c]} -> {after[split][c]}" for c in CLASSES))
    print("TOTAL:", sum(sum(x.values()) for x in before.values()), "->",
          sum(sum(x.values()) for x in after.values()))
    print("DATASET:", args.output.resolve() if args.apply else "not created (DRY-RUN)")
    print("CSV + JSON + PNG:", report.resolve())
    print("B9/B10 source, Detection, RAW: UNCHANGED; VAL/TEST: NO AUGMENTATION")


if __name__ == "__main__":
    main()
