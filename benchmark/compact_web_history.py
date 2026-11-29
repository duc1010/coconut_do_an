"""Compact completed Web job preview JPEGs only, keeping native dimensions.
Original MP4, rendered MP4, crops, gallery, CSV, JSON, DB and logs untouched.
Call only after verified job completion; never during inference.
"""
import json
import os
from pathlib import Path
from PIL import Image

PREVIEW_DIRS = ("frames", "tracking/detection_frames", "final_results/annotated_frames")


def compact_job(run, quality=45):
    run = Path(run).resolve()
    if not (run / "final_results" / "yield_summary.json").is_file():
        raise ValueError("Missing completed job summary")
    marker = run / "preview_compaction.json"
    if marker.is_file():
        return json.loads(marker.read_text(encoding="utf-8"))
    stats = dict(quality=quality, resized=False, files=0, replaced=0,
                 before_bytes=0, after_bytes=0, errors=[])
    for relative in PREVIEW_DIRS:
        folder = run / relative
        if not folder.is_dir() or folder.is_symlink() or not folder.resolve().is_relative_to(run):
            continue
        for path in sorted(folder.glob("frame_*.jpg")):
            if path.is_symlink() or not path.is_file():
                continue
            before = path.stat().st_size
            stats["files"] += 1
            stats["before_bytes"] += before
            temp = path.with_name(path.name + ".compact-tmp")
            try:
                with Image.open(path) as im:
                    size = im.size
                    im.convert("RGB").save(temp, format="JPEG", quality=quality, optimize=True)
                with Image.open(temp) as check:
                    if check.size != size:
                        raise ValueError("Preview dimensions changed")
                    check.load()
                if temp.stat().st_size < before:
                    os.replace(temp, path)
                    stats["replaced"] += 1
            except (OSError, ValueError) as exc:
                stats["errors"].append({"file": str(path.relative_to(run)), "error": str(exc)})
            finally:
                temp.unlink(missing_ok=True)
            stats["after_bytes"] += path.stat().st_size
    stats["saved_bytes"] = stats["before_bytes"] - stats["after_bytes"]
    stats["note"] = "Lossy preview JPEG compression after inference; full-resolution source MP4 retained. Coordinates and frame filenames unchanged. Do not use compressed previews as original training data."
    # Record completion even if individual files were locked, to avoid repeated lossy encoding.
    tmp = marker.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    tmp.replace(marker)
    return stats
