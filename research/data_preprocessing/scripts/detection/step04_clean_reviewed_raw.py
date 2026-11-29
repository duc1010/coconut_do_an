"""B4 - Clean a YOLO detection dataset according to the approved B3 review.

Put this script in scripts/detection/step04_clean_reviewed_raw.py and run:

    python -m scripts.detection.step04_clean_reviewed_raw --dry-run
    python -m scripts.detection.step04_clean_reviewed_raw --apply

Source RAW is NEVER edited. All surviving pairs are copied to:
    data/detection/processed/data_clean/{images,labels}

Every changed bbox, removed image and duplicate choice is logged with a reason.
Requires Pillow and NumPy; Matplotlib is optional for PNG statistics.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import re
import shutil
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CLASS_HARVEST = "dua_can_thu_hoach"
CLASS_FLOWER = "hoa_dua"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing B3 evidence: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def yaml_names(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8-sig")
    try:
        import yaml
        parsed = yaml.safe_load(raw)["names"]
        if isinstance(parsed, list):
            return [str(n) for n in parsed]
        if isinstance(parsed, dict):
            return [str(parsed[k]) for k in sorted(parsed, key=int)]
    except (ImportError, ValueError, TypeError, AttributeError, KeyError):
        pass
    for line in raw.splitlines():
        if line.strip().startswith("names:"):
            names = ast.literal_eval(line.split(":", 1)[1].strip())
            if isinstance(names, list):
                return list(map(str, names))
    raise ValueError(f"Cannot parse class names in {path}")


def index_files(folder: Path, suffixes: set[str]) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    found: dict[str, Path] = {}
    for file in folder.rglob("*"):
        if not file.is_file() or file.suffix.lower() not in suffixes:
            continue
        if file.stem in found:
            raise ValueError(f"Duplicate file stem (ambiguous image-label match): {file.stem}")
        found[file.stem] = file
    return found


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Box:
    line: int
    text: str
    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    @property
    def area(self) -> float:
        return max(0.0, self.w * self.h)


def parse_box(text: str, line: int) -> Box | None:
    cols = text.strip().split()
    if len(cols) != 5:
        return None
    try:
        cid = int(cols[0])
        cx, cy, width, height = map(float, cols[1:])
    except ValueError:
        return None
    if not all(map(math.isfinite, (cx, cy, width, height))):
        return None
    return Box(line, text.strip(), cid, cx, cy, width, height)


def label_rows(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8-sig").splitlines()


def format_box(box: Box) -> str:
    return f"{box.class_id} {box.cx:.10f} {box.cy:.10f} {box.w:.10f} {box.h:.10f}"


def clip_box(box: Box, tolerance: float = 0.000051) -> Box:
    x1, y1, x2, y2 = box.cx - box.w / 2, box.cy - box.h / 2, box.cx + box.w / 2, box.cy + box.h / 2
    maximum_violation = max(0, -x1, -y1, x2 - 1, y2 - 1)
    if maximum_violation > tolerance:
        raise ValueError(f"BBox line {box.line} exceeds the accepted rounding tolerance: {maximum_violation}")
    x1, y1, x2, y2 = (max(0.0, min(1.0, x)) for x in (x1, y1, x2, y2))
    return Box(box.line, box.text, box.class_id, (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1)


def b3_guard_original_line(case: dict, line: str, box: Box | None, source_lines: list[str]) -> None:
    """Fail safely if the B3 flag no longer describes this RAW label line."""
    flag = case["flag"]
    if flag == "bbox_crosses_image_boundary":
        if box is None:
            raise ValueError(f"B3 changed: expected YOLO bbox for {case['case_id']}")
        x1, y1, x2, y2 = box.cx-box.w/2, box.cy-box.h/2, box.cx+box.w/2, box.cy+box.h/2
        if not (min(x1,y1) < 0 or max(x2,y2) > 1):
            raise ValueError(f"B3 changed: expected boundary violation at {case['case_id']}")
        match = dict(re.findall(r"(x1|y1|x2|y2)=(-?\d+(?:\.\d+)?)", case.get("details", "")))
        observed = dict(x1=x1, y1=y1, x2=x2, y2=y2)
        if match and any(abs(float(v)-observed[k]) > 0.00006 for k,v in match.items()):
            raise ValueError(f"B3 coordinates do not match the current RAW line: {case['case_id']}")
    elif flag == "non_positive_bbox_size":
        if box is None or (box.w > 0 and box.h > 0):
            raise ValueError(f"B3 changed: no longer a zero-size box at {case['case_id']}")
    elif flag == "polygon_in_detection_dataset":
        cols = line.split()
        if len(cols) < 7 or len(cols)%2 != 1:
            raise ValueError(f"B3 changed: no longer a polygon at {case['case_id']}")
    elif case["case_id"] == "BB-0020":
        if box is None or box.w <= 0 or box.h <= 0 or max(box.w/box.h,box.h/box.w) < 4.0:
            raise ValueError("BB-0020 no longer has the B3 extreme aspect ratio; do not remove automatically")
    elif case["case_id"] == "BB-0022":
        if box is None or len(source_lines) < 16:
            raise ValueError("BB-0022 line 16 no longer exists; do not delete a different line")
        other = parse_box(source_lines[6], 7)
        if other is None or other.class_id != box.class_id:
            raise ValueError("BB-0022 overlap classes changed; do not auto-delete")
        ax1, ay1, ax2, ay2 = box.cx-box.w/2,box.cy-box.h/2,box.cx+box.w/2,box.cy+box.h/2
        bx1, by1, bx2, by2 = other.cx-other.w/2,other.cy-other.h/2,other.cx+other.w/2,other.cy+other.h/2
        intersection = max(0,min(ax2,bx2)-max(ax1,bx1))*max(0,min(ay2,by2)-max(ay1,by1))
        union = box.area + other.area - intersection
        if union <= 0 or intersection/union < 0.85:
            raise ValueError("BB-0022 IoU no longer >=0.85; do not auto-delete")


def image_info(path: Path) -> tuple[int, int, float, float, float]:
    """Returns (w, h, edge sharpness, mean brightness, highlight+shadow fraction)."""
    with Image.open(path) as handle:
        im = ImageOps.exif_transpose(handle)
        width, height = im.size
        gray = np.asarray(im.convert("L").resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32)
    lap = gray[1:-1, :-2] + gray[1:-1, 2:] + gray[:-2, 1:-1] + gray[2:, 1:-1] - 4 * gray[1:-1, 1:-1]
    sharpness = float(np.var(lap))
    mean = float(np.mean(gray))
    clipped = float(np.mean((gray <= 4) | (gray >= 251)))
    return width, height, sharpness, mean, clipped


def phash(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        small = ImageOps.exif_transpose(source).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        pixels = np.asarray(small, dtype=np.float64)
    n = 32
    k = np.arange(n, dtype=np.float64)[:, None]
    j = np.arange(n, dtype=np.float64)[None, :]
    dct = np.cos(math.pi / n * (j + 0.5) * k)
    result = dct @ pixels @ dct.T
    low = result[:8, :8].reshape(-1)[1:]
    return low > np.median(low)


def draw_labels(im: Image.Image, rows: list[str], color: str, title: str) -> Image.Image:
    background = Image.new("RGB", (540, 460), "#edf1f6")
    preview = ImageOps.exif_transpose(im).convert("RGB")
    preview.thumbnail((520, 405), Image.Resampling.LANCZOS)
    px, py = (540-preview.width)//2, 35 + (405-preview.height)//2
    background.paste(preview, (px, py))
    draw = ImageDraw.Draw(background)
    draw.text((10, 9), title[:76], fill="#14253b")
    for text in rows:
        box = parse_box(text, 0)
        if box is None or box.w <= 0 or box.h <= 0:
            continue
        x1 = px + (box.cx-box.w/2) * preview.width
        y1 = py + (box.cy-box.h/2) * preview.height
        x2 = px + (box.cx+box.w/2) * preview.width
        y2 = py + (box.cy+box.h/2) * preview.height
        draw.rectangle((max(px,x1), max(py,y1), min(px+preview.width,x2), min(py+preview.height,y2)), outline=color, width=2)
    return background


def save_montages(pairs: list[tuple[Image.Image, Image.Image, str]], folder: Path, prefix: str) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for offset in range(0, len(pairs), 6):
        canvas = Image.new("RGB", (1080, 6 * 460), "white")
        selected = pairs[offset:offset+6]
        for pos, (before, after, _) in enumerate(selected):
            canvas.paste(before, (0, pos*460))
            canvas.paste(after, (540, pos*460))
        count += 1
        if len(selected) < 6:
            canvas = canvas.crop((0, 0, 1080, len(selected)*460))
        canvas.save(folder / f"{prefix}_{count:03d}.png", optimize=True)
    return count


def build_decisions(b3_rows: list[dict], image_index: dict[str, Path]) -> dict[tuple[str, int], list[dict]]:
    decisions: dict[tuple[str, int], list[dict]] = defaultdict(list)
    seen_case_ids: set[str] = set()
    for entry in b3_rows:
        case = entry["case_id"]
        if case in seen_case_ids:
            raise ValueError(f"Duplicated B3 case id: {case}")
        seen_case_ids.add(case)
        if entry["category"] not in {"annotation", "bbox"}:
            continue
        if entry["image_a"] not in {p.name for p in image_index.values()}:
            raise ValueError(f"B3 flagged image missing from current RAW: {entry['image_a']}")
        raw_lines = entry["label_line"].split("|")
        if entry["category"] == "bbox" and case == "BB-0022":
            # 383: remove only the visually redundant second box, not both.
            raw_lines = ["16"]
        for token in raw_lines:
            if not token.strip().isdigit():
                raise ValueError(f"Unclear B3 annotation line for {case}: {entry['label_line']}")
            line = int(token)
            decisions[entry["image_a"], line].append(entry)
    return decisions


def process_labels(
    image_index: dict[str, Path], label_index: dict[str, Path],
    decisions: dict[tuple[str, int], list[dict]], names: list[str],
    small_area: float, small_side: int,
) -> tuple[dict[str, list[str]], list[dict], dict[str, list[str]], dict[str, list[str]]]:
    result: dict[str, list[str]] = {}
    changes: list[dict] = []
    before_by_image = {}
    after_by_image = {}
    harvest_id = names.index(CLASS_HARVEST)
    flower_id = names.index(CLASS_FLOWER)
    for stem, path in sorted(image_index.items()):
        lines = label_rows(label_index[stem])
        before_by_image[path.name] = lines
        new_lines: list[str] = []
        with Image.open(path) as im:
            w, h = ImageOps.exif_transpose(im).size
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid dimensions: {path}")
        for lineno, raw in enumerate(lines, 1):
            text = raw.strip()
            if not text:
                continue
            relevant = decisions.get((path.name, lineno), [])
            delete_cases = [d for d in relevant if d["decision"] == "REMOVE_BBOX"]
            fix_cases = [d for d in relevant if d["decision"] == "FIX_BBOX"]
            box = parse_box(text, lineno)
            class_name = names[box.class_id] if box and 0 <= box.class_id < len(names) else "unknown"
            for case in delete_cases + fix_cases:
                b3_guard_original_line(case, text, box, lines)
            new_text = text
            action, reason = "KEEP", ""
            if delete_cases:
                action = "REMOVE_BBOX"
                reason = "; ".join(f"{d['case_id']}: {d.get('notes','B3 confirmed wrong annotation')}" for d in delete_cases)
                new_text = ""
            elif box is None:
                raise ValueError(f"Unsupported or malformed label WITHOUT approved REMOVE_BBOX: {label_index[stem]} line {lineno}: {text[:90]}")
            elif not 0 <= box.class_id < len(names):
                raise ValueError(f"Unknown class ID in {label_index[stem]} at line {lineno}")
            elif fix_cases:
                fixed = clip_box(box)
                new_text = format_box(fixed)
                action, reason = "FIX_BBOX", "B3: clip minor normalized coordinate overshoot to [0,1]; preserve valid object."
                box = fixed
            elif box.w <= 0 or box.h <= 0:
                raise ValueError(f"Unreviewed zero-size box: {label_index[stem]} line {lineno}")
            else:
                # B2 allows boundary round-off <= 1e-6 without recording an
                # issue. B4 must normalize those TOO, otherwise B4's stricter
                # final-geometry check rejects valid images (e.g. 979).
                x1, y1 = box.cx - box.w/2, box.cy - box.h/2
                x2, y2 = box.cx + box.w/2, box.cy + box.h/2
                overflow = max(0.0, -x1, -y1, x2 - 1, y2 - 1)
                if overflow > 0.00000101:
                    raise ValueError(f"Unreviewed out-of-bounds box (exceeds B2 tolerance): {label_index[stem]} line {lineno}, overflow={overflow:.10f}")
                if overflow > 0:
                    fixed = clip_box(box, tolerance=0.00000101)
                    new_text = format_box(fixed)
                    action = "FIX_BBOX"
                    reason = (
                        "NUMERIC_ROUNDING_BELOW_B2_THRESHOLD: coordinates exceeded image "
                        f"by only {overflow:.10f} (<= 0.00000101); clip to [0,1], keep object. "
                        "B2 intentionally did not count this as a structural issue."
                    )
                    box = fixed

            if new_text and box and box.class_id == harvest_id:
                area = box.area
                pixel_min = min(box.w*w, box.h*h)
                if area < small_area or pixel_min < small_side:
                    action = "REMOVE_BBOX"
                    reason = (f"USER RULE: dua_can_thu_hoach too small for reliable learning; "
                              f"area_ratio={area:.9f} (threshold={small_area:.9f}), "
                              f"min_side_px={pixel_min:.2f} (threshold={small_side}).")
                    if fix_cases:
                        reason += " Previously flagged boundary clipping; small-box removal takes precedence."
                    new_text = ""
            if new_text:
                new_lines.append(new_text)
            if action != "KEEP":
                changes.append({
                    "image": path.name, "label_file": label_index[stem].name, "original_line": lineno,
                    "class_id": box.class_id if box else text.split()[0], "class_name": class_name,
                    "action": action, "old_annotation": text, "new_annotation": new_text,
                    "reason": reason, "b3_cases": "|".join(d["case_id"] for d in relevant),
                })
        result[stem] = new_lines
        after_by_image[path.name] = new_lines
    return result, changes, before_by_image, after_by_image


def class_counts(by_stem: dict[str, list[str]], names: list[str], included: set[str], *, validate_geometry: bool = True) -> tuple[Counter, dict[int, set[str]]]:
    cnt = Counter()
    per_class_images: dict[int, set[str]] = defaultdict(set)
    for stem in included:
        for text in by_stem[stem]:
            box = parse_box(text, 0)
            if box is None or not 0 <= box.class_id < len(names):
                raise ValueError(f"Invalid final YOLO line on {stem}: {text}")
            if validate_geometry and (box.w <= 0 or box.h <= 0 or box.cx - box.w/2 < -0.0000001 or box.cy - box.h/2 < -0.0000001 or box.cx+box.w/2 > 1.0000001 or box.cy+box.h/2 > 1.0000001):
                raise ValueError(f"Invalid final geometry on {stem}: {text}")
            cnt[box.class_id] += 1
            per_class_images[box.class_id].add(stem)
    return cnt, per_class_images


def choose_duplicates(
    group_rows: list[dict], image_index: dict[str, Path], before_by_image: dict[str, list[str]],
    clean_labels: dict[str, list[str]], names: list[str], max_phash_dist: int,
) -> tuple[set[str], list[dict], dict[str, tuple[int,int,float,float,float]]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in group_rows:
        groups[row["group_id"]].append(row)
    removed: set[str] = set()
    decisions = []
    metrics: dict[str, tuple[int,int,float,float,float]] = {}
    hashes: dict[str, np.ndarray] = {}
    flower_id = names.index(CLASS_FLOWER)
    for gid, members in sorted(groups.items()):
        if not members:
            continue
        quality = []
        for member in members:
            image_name = member["image"]
            file = image_index.get(Path(image_name).stem)
            if not file or file.name != image_name:
                raise ValueError(f"B3 duplicate image not found in RAW: {image_name}")
            if image_name not in metrics:
                metrics[image_name] = image_info(file)
                hashes[image_name] = phash(file)
            w, h, blur_score, brightness, clip_fraction = metrics[image_name]
            label_count = len(clean_labels[file.stem])
            classes = Counter(parse_box(t, 0).class_id for t in clean_labels[file.stem])
            score = (
                1.5*math.log2(max(1, w*h)) + 0.8*math.log1p(blur_score)
                - 0.5*abs(brightness-125)/125 - 0.7*clip_fraction
                + min(label_count, 30)*0.04 + (0.15 if classes[flower_id] else 0)
            )
            quality.append((score, member, classes))
        quality.sort(key=lambda x: (-x[0], x[1]["image"]))
        best_score, best_member, best_classes = quality[0]
        best_image = best_member["image"]
        for score, member, classes in quality:
            name = member["image"]
            w,h,blur,mean,clip = metrics[name]
            phash_distance = int(np.count_nonzero(hashes[name] != hashes[best_image]))
            if name == best_image:
                action = "KEEP"
                reason = "Best measured quality in this duplicate group (resolution/sharpness/exposure and label coverage)."
            elif phash_distance > max_phash_dist or classes != best_classes:
                action = "KEEP_PROTECT_LABELS"
                reason = (f"Safety guard: pHash distance={phash_distance} or class box counts disagree. "
                          "Retain to avoid deleting unique labels; place in the same Train/Val/Test group.")
            else:
                action = "REMOVE_IMAGE"
                reason = (f"USER RULE: redundant near-duplicate of {best_image}; "
                          f"quality_score={score:.4f} vs kept={best_score:.4f}; "
                          f"pHash Hamming={phash_distance}, class box counts match.")
                removed.add(Path(name).stem)
            decisions.append({
                "group_id": gid, "image": name, "action": action,
                "kept_image": best_image, "reason": reason,
                "width": w, "height": h, "sharpness": f"{blur:.5f}",
                "mean_brightness": f"{mean:.3f}", "clipped_fraction": f"{clip:.5f}",
                "quality_score": f"{score:.5f}", "phash_to_best": phash_distance,
                "valid_bbox_count_after_rules": len(clean_labels[Path(name).stem]),
                "class_bbox_counts": json.dumps({names[k]: v for k, v in classes.items()}, ensure_ascii=False),
            })
    return removed, decisions, metrics


def save_before_after_figures(
    changed: list[dict], image_index: dict[str, Path], before: dict[str, list[str]], after: dict[str,list[str]],
    duplicates: list[dict], folder: Path,
) -> None:
    updates: list[tuple[Image.Image, Image.Image, str]] = []
    changed_images = sorted({r["image"] for r in changed if r["action"] in {"FIX_BBOX", "REMOVE_BBOX"}})
    for filename in changed_images:
        source = image_index[Path(filename).stem]
        with Image.open(source) as im:
            left = draw_labels(im, before[filename], "#e84b4b", f"BEFORE: {filename}")
            right = draw_labels(im, after[filename], "#15a08f", f"AFTER: {filename}")
        updates.append((left, right, filename))
    save_montages(updates, folder / "modified_annotations", "before_after")

    duplicates_pairs: list[tuple[Image.Image, Image.Image, str]] = []
    for row in duplicates:
        if row["action"] != "REMOVE_IMAGE":
            continue
        removed_name = row["image"]
        kept_name = row["kept_image"]
        with Image.open(image_index[Path(removed_name).stem]) as img_removed:
            left = draw_labels(img_removed, before[removed_name], "#e84b4b", f"REMOVE: {removed_name}")
        with Image.open(image_index[Path(kept_name).stem]) as img_kept:
            right = draw_labels(img_kept, after[kept_name], "#15a08f", f"KEEP: {kept_name}")
        duplicates_pairs.append((left, right, removed_name))
    save_montages(duplicates_pairs, folder / "duplicate_comparisons", "remove_vs_keep")


def save_stats_figure(path: Path, before: Counter, after: Counter, names: list[str], images_before: int, images_after: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    xx = np.arange(len(names))
    ax[0].bar(xx-.18, [before[i] for i in xx], .36, label="RAW (valid YOLO rows)", color="#db815d")
    ax[0].bar(xx+.18, [after[i] for i in xx], .36, label="Clean (valid YOLO rows)", color="#298c81")
    ax[0].set_xticks(xx, names, rotation=15)
    ax[0].legend()
    ax[0].set_title("Bounding boxes by class")
    ax[0].set_ylabel("Number of boxes")
    ax[1].bar(["RAW", "CLEAN"], [images_before, images_after], color=["#db815d", "#298c81"])
    ax[1].set_title("Image count before / after cleaning")
    for i, v in enumerate([images_before, images_after]):
        ax[1].text(i, v+3, str(v), ha="center")
    ax[1].set_ylim(0, images_before*1.15)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/detection/raw"))
    parser.add_argument("--review", type=Path, default=Path("b3_review_results/review_decisions_proposed.csv"))
    parser.add_argument("--duplicate-groups", type=Path, default=Path("b3_review_results/duplicate_group_actions.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/detection/processed/data_clean"))
    parser.add_argument("--report-root", type=Path, default=Path("reports/data_processing"))
    parser.add_argument("--harvest-small-area", type=float, default=0.0001,
                        help="Remove dua_can_thu_hoach bbox when area/W/H < this fraction (default: 0.0001=0.01%%).")
    parser.add_argument("--harvest-small-min-side", type=int, default=10,
                        help="Also remove harvest boxes when smallest side < this many pixels (default: 10).")
    parser.add_argument("--max-duplicate-phash", type=int, default=8)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Create reports only; do not copy cleaned dataset.")
    mode.add_argument("--apply", action="store_true", help="Create clean image/label copies, never modify RAW.")
    args = parser.parse_args()

    if not 0 < args.harvest_small_area < 0.01 or not 0 <= args.harvest_small_min_side <= 50:
        parser.error("Unreasonable tiny-box thresholds")
    if args.apply and args.output.exists():
        raise FileExistsError(f"Clean output already exists: {args.output}. Choose a NEW --output; never overwrite a prior dataset.")

    images = index_files(args.raw / "images", IMAGE_EXTS)
    labels = index_files(args.raw / "labels", {".txt"})
    if not images or set(images) != set(labels):
        raise ValueError(f"Unmatched image/label stems. Images: {len(images)}, labels: {len(labels)}; "
                         f"missing-label={len(set(images)-set(labels))}, missing-image={len(set(labels)-set(images))}.")
    names = yaml_names(args.raw / "data.yaml")
    for required in (CLASS_HARVEST, CLASS_FLOWER):
        if required not in names:
            raise ValueError(f"Expected class {required} missing in {args.raw/'data.yaml'}: {names}")

    b3 = read_csv(args.review)
    duplicate_groups = read_csv(args.duplicate_groups)
    decisions = build_decisions(b3, images)
    clean_labels, changes, before_raw, after_raw = process_labels(
        images, labels, decisions, names, args.harvest_small_area, args.harvest_small_min_side
    )
    dropped, dup_actions, _ = choose_duplicates(duplicate_groups, images, before_raw, clean_labels, names, args.max_duplicate_phash)
    no_bbox_images = {stem for stem in images if not clean_labels[stem]}
    keep_stems = set(images) - dropped - no_bbox_images

    # The 2 source polygons and zero-size boxes were not valid YOLO boxes.
    original_valid = {}
    for stem, lines in before_raw.items():
        original_valid[Path(stem).stem] = [line.strip() for line in lines if (b := parse_box(line, 0)) and b.w > 0 and b.h > 0 and 0 <= b.class_id < len(names)]
    old_count, old_class_images = class_counts(original_valid, names, set(images), validate_geometry=False)
    new_count, new_class_images = class_counts(clean_labels, names, keep_stems)

    now = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report_dir = args.report_root / f"04_cleaning_{'preview_' if args.dry_run else ''}{now}"
    if report_dir.exists():
        raise FileExistsError(report_dir)
    report_dir.mkdir(parents=True)
    image_manifest = []
    duplicate_reason_by_image = {Path(row["image"]).stem: row["reason"] for row in dup_actions if row["action"] == "REMOVE_IMAGE"}
    for stem, image in sorted(images.items()):
        reason = (duplicate_reason_by_image[stem] if stem in dropped else
                  "All remaining detection annotations were invalid or removed by user-approved small-box rules; do not train this image as a false background." if stem in no_bbox_images else
                  "Kept image-label pair after B4 cleaning.")
        image_manifest.append({
            "image": image.name, "label": labels[stem].name,
            "action": ("REMOVE_DUPLICATE_IMAGE_AND_LABEL" if stem in dropped else
                       "REMOVE_IMAGE_NO_REMAINING_VALID_BBOX" if stem in no_bbox_images else "KEEP_PAIR"),
            "reason": reason,
            "image_sha256": digest(image), "label_sha256": digest(labels[stem]),
            "valid_bbox_before": len(original_valid[stem]),
            "valid_bbox_after_rules": len(clean_labels[stem]),
            "included_in_clean": stem in keep_stems,
        })
    for entry in changes:
        entry["included_in_clean"] = Path(entry["image"]).stem in keep_stems
    write_csv(report_dir / "bbox_changes.csv", changes,
              ["image","label_file","original_line","class_id","class_name","action","old_annotation","new_annotation","reason","b3_cases","included_in_clean"])
    write_csv(report_dir / "duplicate_decisions.csv", dup_actions,
              ["group_id","image","action","kept_image","reason","width","height","sharpness","mean_brightness","clipped_fraction","quality_score","phash_to_best","valid_bbox_count_after_rules","class_bbox_counts"])
    write_csv(report_dir / "image_manifest.csv", image_manifest,
              ["image","label","action","reason","image_sha256","label_sha256","valid_bbox_before","valid_bbox_after_rules","included_in_clean"])
    stats = []
    for i, name in enumerate(names):
        stats.append({"class_id": i, "class_name": name, "boxes_before": old_count[i], "boxes_after": new_count[i],
                      "images_before": len(old_class_images[i]), "images_after": len(new_class_images[i]),
                      "boxes_removed": old_count[i]-new_count[i]})
    write_csv(report_dir / "class_before_after.csv", stats,
              ["class_id", "class_name", "boxes_before", "boxes_after", "images_before", "images_after", "boxes_removed"])

    save_before_after_figures(changes, {p.name: p for p in images.values()} | images,
                              before_raw, after_raw, dup_actions, report_dir / "figures")
    save_stats_figure(report_dir / "figures" / "summary_before_after.png", old_count, new_count, names, len(images), len(keep_stems))

    source_actions = Counter(c["action"] for c in changes)
    duplicate_actions = Counter(r["action"] for r in dup_actions)
    duplicate_by_image = {r["image"]: r for r in dup_actions}
    changes_by_line = defaultdict(list)
    for change in changes:
        changes_by_line[change["image"], str(change["original_line"])].append(change)
    dispositions = []
    for case in b3:
        source_image = case["image_a"]
        source_stem = Path(source_image).stem
        approved = case["decision"]
        actual = "KEEP"
        reason = "User approved keeping the sample; no automatic deletion for image quality or unusual flower bounding boxes."
        if source_stem not in keep_stems:
            actual = "IMAGE_EXCLUDED_FROM_CLEAN"
            reason = next((r["reason"] for r in image_manifest if r["image"] == source_image), "Image excluded; no separate bbox edit needed.")
        elif case["category"] in {"annotation", "bbox"}:
            target_line = "16" if case["case_id"] == "BB-0022" else case["label_line"].split("|")[0]
            applied = changes_by_line.get((source_image, target_line), [])
            if applied:
                last = applied[-1]
                actual = last["action"]
                reason = last["reason"]
            else:
                actual = "KEEP"
                reason = ("Visually accepted unusual bbox, including close-up coconut flower. "
                          "Very small harvest-coconut boxes are processed separately by numeric threshold.")
        elif case["category"] == "duplicate":
            relevant = [duplicate_by_image.get(case["image_a"]), duplicate_by_image.get(case["image_b"])]
            relevant = [r for r in relevant if r]
            actual = "/".join(r["action"] for r in relevant)
            reason = " | ".join(r["reason"] for r in relevant)
        dispositions.append({
            "case_id": case["case_id"], "category": case["category"], "image": source_image,
            "other_image": case.get("image_b", ""), "label_line": case.get("label_line", ""),
            "flag": case["flag"], "b3_decision": approved,
            "b4_actual": actual, "reason": reason,
        })
    write_csv(report_dir / "review_case_dispositions.csv", dispositions,
              ["case_id", "category", "image", "other_image", "label_line", "flag", "b3_decision", "b4_actual", "reason"])
    summary = {
        "mode": "APPLY" if args.apply else "DRY_RUN",
        "raw_dataset_untouched": True,
        "raw_image_count": len(images), "planned_clean_image_count": len(keep_stems),
        "raw_valid_yolo_bbox_count": sum(old_count.values()),
        "planned_clean_bbox_count": sum(new_count.values()),
        "cleaned_label_rows_count": sum(map(len, (clean_labels[x] for x in keep_stems))),
        "bbox_actions": dict(source_actions), "duplicate_actions": dict(duplicate_actions),
        "removed_images_with_no_remaining_bbox": len(no_bbox_images - dropped),
        "tiny_harvest_area_fraction": args.harvest_small_area,
        "tiny_harvest_min_side_pixels": args.harvest_small_min_side,
        "class_names": names, "report_dir": str(report_dir), "clean_dir": str(args.output) if args.apply else None,
        "notes": "All B3 cases logged in review_case_dispositions.csv; individual edits in bbox_changes.csv and duplicate_decisions.csv. Class imbalance may change."
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.apply:
        stage = args.output.parent / f"{args.output.name}.STAGING_{now}"
        stage_images, stage_labels = stage / "images", stage / "labels"
        stage_images.mkdir(parents=True)
        stage_labels.mkdir(parents=True)
        for stem in sorted(keep_stems):
            shutil.copy2(images[stem], stage_images / images[stem].name)
            new_label = "\n".join(clean_labels[stem]) + ("\n" if clean_labels[stem] else "")
            (stage_labels / labels[stem].name).write_text(new_label, encoding="utf-8")
        # Metadata describes RAW source; update paths for clean dataset.
        shutil.copy2(args.raw / "data.yaml", stage / "data.yaml")
        written_images = index_files(stage_images, IMAGE_EXTS)
        written_labels = index_files(stage_labels, {".txt"})
        if set(written_images) != keep_stems or set(written_labels) != keep_stems:
            raise RuntimeError(f"Staging dataset pair mismatch; preserved for diagnosis: {stage}")
        # Atomic name swap after complete validation, with no overwrite.
        if args.output.exists():
            raise FileExistsError(args.output)
        stage.rename(args.output)

    print("\n=== B4 COCONUT RAW DATA CLEANING ===")
    print(f"Mode: {'APPLY (new clean dataset created)' if args.apply else 'DRY-RUN (nothing copied)'}")
    print(f"Images: {len(images)} -> {len(keep_stems)}")
    print(f"Valid YOLO boxes: {sum(old_count.values())} -> {sum(new_count.values())}")
    print(f"BBox actions: {dict(source_actions)}")
    print(f"Duplicate group actions: {dict(duplicate_actions)}")
    print(f"Cleaned output: {args.output if args.apply else 'not created in dry-run'}")
    print(f"CSV, JSON, PNG reports: {report_dir}")
    print("RAW images and labels: UNCHANGED")


if __name__ == "__main__":
    main()
