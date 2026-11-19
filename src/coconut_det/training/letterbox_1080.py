"""Full-scene 1080x1080 letterbox for Detection V4 (never stretch objects).

The ORIGINAL images/YOLO labels are read-only. A same-count working dataset is
created below runs/. Each image is scaled isotropically and padded, not cropped.
All training/validation/testing labels are transformed by the same affine map.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image

from src.coconut_core.experiment_audit import IMAGE_EXTS, detection_dirs

SPLITS = ("train", "val", "test")
PADDING_RGB = (114, 114, 114)


def letterbox_settings(config):
    data = config["data"]
    if data.get("input_policy") != "letterbox_square_preserve_ratio":
        raise ValueError("Detection requires input_policy: letterbox_square_preserve_ratio")
    size = int(data.get("image_size", 0))
    if size != 1080:
        raise ValueError("This experiment requires data.image_size=1080 exactly")
    return size


def letterbox_geometry(width: int, height: int, size: int = 1080):
    if width <= 0 or height <= 0 or size <= 0:
        raise ValueError("Invalid source/target image dimensions")
    ratio = min(size / width, size / height)
    scaled_width = max(1, min(size, int(round(width * ratio))))
    scaled_height = max(1, min(size, int(round(height * ratio))))
    pad_left = (size - scaled_width) // 2
    pad_top = (size - scaled_height) // 2
    # sx/sy differ only by unavoidable integer pixel rounding (<1 source pixel).
    return {
        "source_width": width,
        "source_height": height,
        "target_size": size,
        "scaled_width": scaled_width,
        "scaled_height": scaled_height,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "scale_x": scaled_width / width,
        "scale_y": scaled_height / height,
    }


def letterbox_image(image: Image.Image, size: int = 1080):
    source = image.convert("RGB")
    width, height = source.size
    geo = letterbox_geometry(width, height, size)
    resized = source.resize(
        (geo["scaled_width"], geo["scaled_height"]),
        resample=Image.Resampling.LANCZOS,
    ) if (width, height) != (geo["scaled_width"], geo["scaled_height"]) else source
    canvas = Image.new("RGB", (size, size), PADDING_RGB)
    canvas.paste(resized, (geo["pad_left"], geo["pad_top"]))
    return canvas, geo


def transform_yolo_labels(label_text: str, geo: dict):
    """Keep the source object's full box; map it to the padded square."""
    lines = []
    w = geo["source_width"]
    h = geo["source_height"]
    s = geo["target_size"]
    for row_number, raw in enumerate(label_text.splitlines(), 1):
        if not raw.strip():
            continue
        tokens = raw.split()
        if len(tokens) != 5:
            raise ValueError(f"Invalid YOLO label at row {row_number}: {raw}")
        c = int(tokens[0])
        x, y, bw, bh = map(float, tokens[1:])
        if c != 0 or any(not math.isfinite(v) for v in (x,y,bw,bh)):
            raise ValueError(f"Expected one-class finite YOLO box at row {row_number}")
        if bw <= 0 or bh <= 0:
            raise ValueError(f"Nonpositive bbox at row {row_number}")
        # x/y coordinates are relative to ORIGINAL pixel dimensions.
        new_x = (x * w * geo["scale_x"] + geo["pad_left"]) / s
        new_y = (y * h * geo["scale_y"] + geo["pad_top"]) / s
        new_w = (bw * w * geo["scale_x"]) / s
        new_h = (bh * h * geo["scale_y"]) / s
        if (new_x-new_w/2 < -1e-5 or new_y-new_h/2 < -1e-5 or
                new_x+new_w/2 > 1+1e-5 or new_y+new_h/2 > 1+1e-5):
            raise ValueError(f"Box is outside source image at row {row_number}")
        lines.append(f"{c} {new_x:.10f} {new_y:.10f} {new_w:.10f} {new_h:.10f}")
    return "\n".join(lines) + ("\n" if lines else "")


def _source_signature(source_root: Path):
    parts = []
    for split in SPLITS:
        image_dir, label_dir = detection_dirs(source_root, split)
        images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for image_path in images:
            label_path = label_dir / (image_path.stem + ".txt")
            if not label_path.is_file():
                raise FileNotFoundError(label_path)
            for path in (image_path, label_path):
                stat = path.stat()
                parts.append(f"{path.relative_to(source_root)}|{stat.st_size}|{stat.st_mtime_ns}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def inspect_full_scene(source_root: Path, size: int):
    """Header-only preview: no pixel conversion or source writes."""
    result = {}
    for split in SPLITS:
        image_dir, _ = detection_dirs(source_root, split)
        n, resized, padded = 0, 0, 0
        dimensions = Counter()
        for path in image_dir.iterdir():
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            with Image.open(path) as img:
                w, h = img.size
            geo = letterbox_geometry(w, h, size)
            dimensions[(w, h)] += 1
            n += 1
            resized += (geo["scaled_width"],geo["scaled_height"]) != (w,h)
            padded += geo["scaled_width"] != size or geo["scaled_height"] != size
        if n == 0:
            raise ValueError(f"No images in {image_dir}")
        result[split] = {
            "source_images": n,
            "output_images": n,
            "scaled_isotropically": resized,
            "padded": padded,
            "most_common_source_sizes": [list(x) for x in dimensions.most_common(5)],
        }
    return result


def prepare_letterbox_cache(source_root, output_root, size=1080):
    """Build an isolated full-scene dataset, including TEST, for all 3 detectors.

    Never touches source files. Refuses an inconsistent/stale run cache; does
    not silently overwrite already generated files or reuse another dataset.
    """
    source_root = Path(source_root).resolve()
    output_root = Path(output_root).resolve()
    if output_root == source_root or source_root in output_root.parents:
        raise ValueError("Cache must not be placed inside the source dataset")
    manifest_path = output_root / "letterbox_manifest.json"
    expected = {
        "source_root": str(source_root),
        "size": size,
        "source_signature": _source_signature(source_root),
        "strategy": "uniform-aspect-ratio-resize-then-pad-full-scene-no-crop",
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(previous.get(k) != value for k, value in expected.items()):
            raise RuntimeError(f"Stale cache. Use a new project.name: {manifest_path}")
        for split in SPLITS:
            image_dir, _ = detection_dirs(source_root, split)
            dest_img = output_root / split / "images"
            dest_lbl = output_root / split / "labels"
            for src in image_dir.iterdir():
                if src.is_file() and src.suffix.lower() in IMAGE_EXTS:
                    if not (dest_img / f"{src.stem}.png").is_file() or not (dest_lbl / f"{src.stem}.txt").is_file():
                        raise RuntimeError(f"Incomplete cache at {output_root}; inspect/recreate in a NEW run")
        return output_root

    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Nonempty cache without complete manifest: {output_root}")
    records = {}
    for split in SPLITS:
        image_dir, label_dir = detection_dirs(source_root, split)
        target_image_dir = output_root / split / "images"
        target_label_dir = output_root / split / "labels"
        target_image_dir.mkdir(parents=True, exist_ok=True)
        target_label_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        geometries = []
        for source in sorted(image_dir.iterdir()):
            if not source.is_file() or source.suffix.lower() not in IMAGE_EXTS:
                continue
            with Image.open(source) as img:
                canvas, geo = letterbox_image(img, size)
            label_file = label_dir / f"{source.stem}.txt"
            out_image = target_image_dir / f"{source.stem}.png"
            out_label = target_label_dir / f"{source.stem}.txt"
            if out_image.exists() or out_label.exists():
                raise FileExistsError(f"Duplicate image stem or partial cache: {source.stem}")
            updated_labels = transform_yolo_labels(label_file.read_text("utf-8-sig"), geo)
            canvas.save(out_image, format="PNG", compress_level=4)
            out_label.write_text(updated_labels, encoding="utf-8")
            geometries.append({"file": source.name, **geo})
            count += 1
        records[split] = {"images": count, "geometry": geometries}
    manifest_path.write_text(json.dumps({**expected, "splits": records}, indent=2), encoding="utf-8")
    return output_root
