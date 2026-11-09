"""B2: READ-ONLY quality assessment of a YOLO object-detection RAW dataset.

Install: pip install pillow numpy matplotlib
Place at: scripts/detection/step02_quality_assessment.py
Run at repository root: python -m scripts.detection.step02_quality_assessment

No images or labels are edited, moved or removed. All findings are written to
reports/data_processing/02_quality_assessment/ for review during B3.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SETTINGS = {
    "near_duplicate_phash_hamming": 4,
    "blur_laplacian_variance_below": 20.0,
    "possible_noise_residual_above": 16.0,
    "possible_dark_mean_below": 55.0,
    "possible_bright_mean_above": 205.0,
    "clipped_pixel_fraction_above": 0.30,
    "very_small_bbox_area_below": 0.0001,
    "very_large_bbox_area_above": 0.60,
    "extreme_bbox_aspect_above": 5.0,
    "same_class_overlap_iou_above": 0.90,
}


def class_names(yaml_file: Path) -> list[str]:
    if not yaml_file.exists():
        raise FileNotFoundError(f"Missing data.yaml: {yaml_file}")
    raw = yaml_file.read_text(encoding="utf-8-sig")
    try:
        import yaml
        names = yaml.safe_load(raw)["names"]
        if isinstance(names, list):
            return [str(s) for s in names]
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
    except (ImportError, TypeError, KeyError, AttributeError, ValueError):
        pass
    for line in raw.splitlines():
        if line.strip().startswith("names:"):
            value = line.split(":", 1)[1].strip()
            if value.startswith("["):
                return [str(x) for x in ast.literal_eval(value)]
    raise ValueError("data.yaml must include readable `names:` entries")


def save_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def issue(issues: list[dict], filename: str, line: int | str, kind: str, detail: str) -> None:
    issues.append({"image": filename, "line": line, "issue": kind, "details": detail})


def bbox_iou(a: tuple[float, float, float, float],
             b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (area_a + area_b - inter) if area_a + area_b - inter > 0 else 0.0


def inspect_label(path: Path, image_name: str, names: list[str],
                  issues: list[dict], outliers: list[dict]) -> int:
    """Inspect format and geometry. Do not silently 'fix' borderline boxes."""
    valid_boxes = []
    count = 0
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = raw.split()
        if not parts:
            continue
        count += 1
        try:
            cid = int(parts[0])
            if str(cid) != parts[0] or cid not in range(len(names)):
                issue(issues, image_name, line_number, "invalid_class_id", raw)
                continue
            coords = [float(v) for v in parts[1:]]
            if not all(math.isfinite(v) for v in coords):
                issue(issues, image_name, line_number, "nonfinite_coordinate", raw)
                continue
        except (ValueError, TypeError):
            issue(issues, image_name, line_number, "malformed_annotation", raw)
            continue
        if len(coords) != 4:
            if len(coords) >= 6 and len(coords) % 2 == 0:
                issue(issues, image_name, line_number, "polygon_in_detection_dataset",
                      f"{len(coords)//2} vertices; convert to detection bbox after review")
            else:
                issue(issues, image_name, line_number, "wrong_column_count",
                      f"expected 5 columns, found {len(parts)}")
            continue
        cx, cy, w, h = coords
        if w <= 0 or h <= 0:
            issue(issues, image_name, line_number, "non_positive_bbox_size", f"w={w}, h={h}")
            continue
        x1, y1, x2, y2 = cx - w/2, cy - h/2, cx + w/2, cy + h/2
        if min(cx, cy, w, h) < 0 or max(cx, cy, w, h) > 1 or (
            x1 < -1e-6 or y1 < -1e-6 or x2 > 1+1e-6 or y2 > 1+1e-6
        ):
            issue(issues, image_name, line_number, "bbox_crosses_image_boundary",
                  f"x1={x1:.5f}; y1={y1:.5f}; x2={x2:.5f}; y2={y2:.5f}")
            # Still inspect its scale, but record it as an invalid original box.
        if x2 <= 0 or y2 <= 0 or x1 >= 1 or y1 >= 1:
            issue(issues, image_name, line_number, "bbox_fully_outside_image", str(coords))
            continue
        label = names[cid]
        area = w*h
        aspect = max(w/h, h/w)
        for kind, threshold, actual in (
            ("very_large_bbox", SETTINGS["very_large_bbox_area_above"], area),
            ("very_small_bbox", SETTINGS["very_small_bbox_area_below"], area),
            ("extreme_bbox_aspect", SETTINGS["extreme_bbox_aspect_above"], aspect),
        ):
            candidate = (actual > threshold if kind != "very_small_bbox" else actual < threshold)
            if candidate:
                outliers.append({"image": image_name, "line": str(line_number),
                                 "class": label, "flag": kind, "details": f"value={actual:.6f}"})
        valid_boxes.append((cid, (x1, y1, x2, y2), line_number))

    # A high-IoU same-class pair may be correct when two objects overlap.
    for pos, (cid_a, a, line_a) in enumerate(valid_boxes):
        for cid_b, b, line_b in valid_boxes[pos + 1:]:
            if cid_a != cid_b:
                continue
            iou = bbox_iou(a, b)
            if iou > SETTINGS["same_class_overlap_iou_above"]:
                outliers.append({"image": image_name, "line": f"{line_a}|{line_b}",
                                 "class": names[cid_a], "flag": "high_same_class_overlap",
                                 "details": f"IoU={iou:.4f}"})
    return count


def perceptual_hash(gray: Image.Image) -> int:
    # 32x32 low-frequency DCT, compatible with standard 64-bit pHash concept.
    values = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    n = 32
    cols = np.arange(n, dtype=np.float32)
    freqs = np.arange(8, dtype=np.float32)[:, None]
    cosine = np.cos(np.pi * (2*cols + 1) * freqs/(2*n))
    low = cosine @ values @ cosine.T
    pixels = low.ravel()[1:]
    median = float(np.median(pixels))
    bits = (low.ravel() > median)[:64]
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def image_metrics(path: Path) -> tuple[dict, int]:
    with Image.open(path) as source:
        source.verify()
    with Image.open(path) as source:
        gray = ImageOps.exif_transpose(source).convert("L")
        width, height = gray.size
        gray.thumbnail((512, 512), Image.Resampling.LANCZOS)
        small = np.asarray(gray, dtype=np.float32)
        lap = (small[:-2, 1:-1] + small[2:, 1:-1] + small[1:-1, :-2] +
               small[1:-1, 2:] - 4*small[1:-1, 1:-1])
        blur_score = float(lap.var()) if min(small.shape) > 3 else 0.0
        median_filtered = np.asarray(gray.filter(ImageFilter.MedianFilter(3)), dtype=np.float32)
        texture_score = float(np.mean(np.abs(small - median_filtered)))
        metrics = {
            "image": path.name, "width": width, "height": height,
            "mean_luminance": round(float(small.mean()), 2),
            "laplacian_variance": round(blur_score, 2),
            "median_filter_residual": round(texture_score, 2),
            "highlight_fraction": round(float(np.mean(small >= 250)), 4),
            "shadow_fraction": round(float(np.mean(small <= 5)), 4),
        }
        return metrics, perceptual_hash(gray)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def chart_counts(output: Path, issues: list[dict], flags: list[dict],
                 outliers: list[dict], duplicates: list[dict], nimages: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = ["Images", "Annotation errors", "Quality flags", "BBox review flags", "Near-dup pairs"]
    values = [nimages, len(issues), len(flags), len(outliers), len(duplicates)]
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    colors = ["#5b91c5", "#d95f59", "#e7a257", "#9e84cd", "#4daca0"]
    bars = ax.bar(bins, values, color=colors, width=.65)
    ax.set_ylabel("Records / pairs (different units)")
    ax.set_title("COCONUT DETECTION — RAW QUALITY ASSESSMENT", weight="bold", fontsize=16)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, val, str(val), ha="center", va="bottom", weight="bold")
    fig.savefig(output / "quality_overview.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    classes = Counter(row["issue"] for row in issues)
    fig, ax = plt.subplots(figsize=(12, max(4, .56*len(classes)+2)), layout="constrained")
    if classes:
        ordered = classes.most_common()[::-1]
        bars = ax.barh([k for k, _ in ordered], [v for _, v in ordered], color="#cb6960")
        ax.bar_label(bars, padding=4)
        ax.set_xlim(0, max(classes.values())*1.2+1)
    else:
        ax.text(.5, .5, "NO STRUCTURAL ERRORS FOUND", va="center", ha="center", transform=ax.transAxes)
    ax.set_title("DETECTED ANNOTATION / FILE ERRORS", weight="bold", fontsize=15)
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
    fig.savefig(output / "annotation_errors.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    bins = Counter(row["flag"] for row in flags + outliers)
    fig, ax = plt.subplots(figsize=(12, max(4.5, .48*len(bins)+2)), layout="constrained")
    if bins:
        ordered = bins.most_common()[::-1]
        bars = ax.barh([k for k, _ in ordered], [v for _, v in ordered], color="#8e99c8")
        ax.bar_label(bars, padding=4)
        ax.set_xlim(0, max(bins.values())*1.25+1)
    ax.set_title("REVIEW FLAGS — NOT CONFIRMED ERRORS", weight="bold", fontsize=15)
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
    fig.savefig(output / "review_flag_types.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def review_contact_sheet(image_dir: Path, images: dict[str, Path],
                         pairs: list[dict], output: Path) -> None:
    if not pairs:
        return
    chosen = pairs[:12]
    cols, rows = 2, math.ceil(len(chosen)/2)
    tile_w, tile_h = 650, 270
    canvas = Image.new("RGB", (cols*tile_w, rows*tile_h), "#f8fafb")
    draw = ImageDraw.Draw(canvas)
    for idx, pair in enumerate(chosen):
        x, y = (idx % cols)*tile_w, (idx // cols)*tile_h
        draw.text((x+8,y+8), f"PAIR {idx+1} | pHash distance: {pair['distance']}", fill="black")
        for side, key in enumerate(("image_a", "image_b")):
            name = pair[key]
            path = images.get(name)
            if path is None:
                continue
            try:
                with Image.open(path) as f:
                    small = ImageOps.exif_transpose(f).convert("RGB")
                    small.thumbnail((305, 210), Image.Resampling.LANCZOS)
                    px = x + 8 + side*325 + (305-small.width)//2
                    canvas.paste(small,(px,y+42))
                draw.text((x+8+side*325, y+254), name[:37], fill="#163451")
            except Exception:
                pass
    canvas.save(output / "near_duplicate_preview.png")


def main():
    parser = argparse.ArgumentParser(description="B2: Detect errors and review flags; do not change RAW")
    parser.add_argument("--raw", default="data/detection/raw")
    parser.add_argument("--output", default="reports/data_processing/02_quality_assessment")
    args = parser.parse_args()
    raw = Path(args.raw).resolve()
    image_dir, label_dir = raw / "images", raw / "labels"
    names = class_names(raw / "data.yaml")
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Missing RAW images or labels: {raw}")
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Report folder is not empty: {output}. Use another --output directory.")
    images = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    labels = sorted(label_dir.rglob("*.txt"))
    stems = defaultdict(list)
    for path in images:
        stems[path.stem].append(path)
    lab_stems = defaultdict(list)
    for path in labels:
        lab_stems[path.stem].append(path)
    issues, quality_flags, outliers = [], [], []
    for stem, paths in stems.items():
        if len(paths) > 1:
            issue(issues, stem, "", "duplicate_image_filename_stem", str([p.name for p in paths]))
        if stem not in lab_stems:
            issue(issues, paths[0].name, "", "missing_label_file", "No matching TXT label")
    for stem, paths in lab_stems.items():
        if stem not in stems:
            issue(issues, paths[0].name, "", "orphan_label_file", "No matching image")
        if len(paths) > 1:
            issue(issues, paths[0].name, "", "duplicate_label_filename_stem", str([p.name for p in paths]))
    for path in labels:
        representative = stems.get(path.stem, [path])[0].name
        inspect_label(path, representative, names, issues, outliers)

    metrics, hashes, phashes = [], defaultdict(list), {}
    unique_images_by_name = {}
    for path in images:
        unique_images_by_name[path.name] = path
        try:
            info, ph = image_metrics(path)
            metrics.append(info)
            phashes[path.name] = ph
            hashes[sha256(path)].append(path.name)
            possible = []
            if info["laplacian_variance"] < SETTINGS["blur_laplacian_variance_below"]:
                possible.append("possible_blur")
            if info["median_filter_residual"] > SETTINGS["possible_noise_residual_above"]:
                possible.append("possible_noise_or_texture")
            if info["mean_luminance"] < SETTINGS["possible_dark_mean_below"]:
                possible.append("possibly_too_dark")
            if info["mean_luminance"] > SETTINGS["possible_bright_mean_above"]:
                possible.append("possibly_too_bright")
            if info["highlight_fraction"] > SETTINGS["clipped_pixel_fraction_above"]:
                possible.append("heavy_highlight_clipping")
            if info["shadow_fraction"] > SETTINGS["clipped_pixel_fraction_above"]:
                possible.append("heavy_shadow_clipping")
            for name in possible:
                quality_flags.append({"image": path.name, "flag": name,
                                      "details": json.dumps(info, ensure_ascii=False)})
        except Exception as exc:
            issue(issues, path.name, "", "image_decode_error", str(exc))

    exact_groups = [g for g in hashes.values() if len(g) > 1]
    exact_rows = [{"group_id": idx, "image": image, "group_size": len(group)}
                  for idx, group in enumerate(exact_groups, 1) for image in group]
    hash_list = sorted(phashes.items())
    near_pairs = []
    for idx, (name_a, h_a) in enumerate(hash_list):
        for name_b, h_b in hash_list[idx+1:]:
            distance = (h_a ^ h_b).bit_count()
            if distance <= SETTINGS["near_duplicate_phash_hamming"]:
                near_pairs.append({"image_a": name_a, "image_b": name_b, "distance": distance,
                                   "status": "candidate_not_confirmed"})

    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "issues.csv", ["image", "line", "issue", "details"], issues)
    save_csv(output / "quality_flags.csv", ["image", "flag", "details"], quality_flags)
    save_csv(output / "bbox_outliers.csv", ["image", "line", "class", "flag", "details"], outliers)
    save_csv(output / "near_duplicate_candidates.csv", ["image_a", "image_b", "distance", "status"], near_pairs)
    save_csv(output / "exact_duplicates.csv", ["group_id", "image", "group_size"], exact_rows)
    save_csv(output / "image_quality_metrics.csv",
             ["image", "width", "height", "mean_luminance", "laplacian_variance",
              "median_filter_residual", "highlight_fraction", "shadow_fraction"], metrics)
    counts = Counter(row["issue"] for row in issues)
    summary = {
        "image_files": len(images), "label_txt_files": len(labels),
        "confirmed_issue_records": len(issues),
        "images_with_confirmed_issues": len(set(r["image"] for r in issues)),
        "quality_flag_records": len(quality_flags),
        "images_with_quality_flags": len(set(r["image"] for r in quality_flags)),
        "bbox_outlier_flag_records": len(outliers),
        "images_with_bbox_outlier_flags": len(set(r["image"] for r in outliers)),
        "exact_duplicate_groups": len(exact_groups),
        "near_duplicate_candidate_pairs": len(near_pairs),
    }
    save_csv(output / "summary.csv", ["metric", "value"],
             [{"metric": k, "value": v} for k, v in summary.items()])
    save_csv(output / "issue_types.csv", ["issue", "count"],
             [{"issue": k, "count": v} for k, v in counts.most_common()])
    (output / "audit_settings.json").write_text(json.dumps(SETTINGS, indent=2), encoding="utf-8")
    chart_counts(output, issues, quality_flags, outliers, near_pairs, len(images))
    review_contact_sheet(image_dir, unique_images_by_name, near_pairs, output)

    print("\n=== B2: RAW QUALITY ASSESSMENT (READ-ONLY) ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("\nCONFIRMED STRUCTURAL ISSUES:")
    for name, count in counts.most_common():
        print(f"  {name}: {count}")
    print("\nQUALITY / BBOX FLAGS ARE CANDIDATES ONLY, NOT CONFIRMED ERRORS.")
    print(f"Saved CSV + PNG to: {output}")
    print("RAW data unchanged. Do not delete samples before B3 visual review.")


if __name__ == "__main__":
    main()
