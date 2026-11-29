"""B10: Audit manually cleaned Classification crops against the official B9 manifest.

Place at scripts/classification/step10.py and run from repository root:

python -m scripts.classification.step10 --dry-run
python -m scripts.classification.step10 --apply

This is READ-ONLY for the Classification dataset. '--apply' means FINALIZE the
audit report, not delete/move/copy pictures. User has already reviewed B9 crops
and deleted some directly. Missing images cannot reveal their deletion reason.

Requires: matplotlib; no Pillow dependency for counting.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

SPLITS = ("train", "val", "test")
CLASSES = ("mature_coconut", "young_coconut", "coconut_flower")
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DECISIONS_REMOVED = {"REMOVE_BLUR", "REMOVE_BAD_CROP", "REMOVE_WRONG_OBJECT"}
ALL_DECISIONS = {"KEEP", "RECLASSIFY"} | DECISIONS_REMOVED


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required B9 report: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not required.issubset(set(reader.fieldnames or ())):
            raise ValueError(f"CSV missing fields {required - set(reader.fieldnames or ())}: {path}")
        return list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def key_for(split: str, class_name: str, filename: str) -> tuple[str, str, str]:
    return (split.casefold(), class_name.casefold(), filename.casefold())


def resolve_b9_report(reports_root: Path, explicit: Path | None,
                      dataset: Path) -> Path:
    if explicit is not None:
        return explicit
    candidates = sorted(
        (p for p in reports_root.glob("09_classification_crops_*")
         if p.is_dir() and "preview" not in p.name and (p / "crop_manifest.csv").is_file()),
        reverse=True,
    )
    for candidate in candidates:
        validation_file = candidate / "validation.json"
        if not validation_file.is_file():
            continue
        try:
            validation = json.loads(validation_file.read_text(encoding="utf-8"))
            source_name = Path(str(validation.get("source") or "").replace("\\", "/")).name
            output_name = Path(str(validation.get("output") or "").replace("\\", "/")).name
        except (ValueError, OSError):
            continue
        if source_name == "dataset_split" and output_name == dataset.name:
            return candidate
    raise FileNotFoundError(
        "Cannot find official B9 APPLY report for this dataset. "
        "Pass --b9-report reports/data_processing/09_classification_crops_YYYY..."
    )


def load_baseline(report: Path) -> tuple[dict, dict]:
    manifest = read_csv(report / "crop_manifest.csv",
                        {"split", "class_name", "crop_file"})
    summary = read_csv(report / "split_class_statistics.csv",
                       {"split", "class_name", "source_bboxes", "generated_crops"})
    original = {}
    for row in manifest:
        split, cls, fname = row["split"].strip().lower(), row["class_name"].strip(), row["crop_file"].strip()
        if split not in SPLITS or cls not in CLASSES or not fname or Path(fname).name != fname:
            raise ValueError(f"Invalid B9 crop_manifest row: {row}")
        k = key_for(split, cls, fname)
        if k in original:
            raise ValueError(f"Duplicate B9 manifest row: {k}")
        original[k] = row
    baseline = {}
    for row in summary:
        split, cls = row["split"].strip().lower(), row["class_name"].strip()
        if split not in SPLITS or cls not in CLASSES or (split, cls) in baseline:
            raise ValueError(f"Invalid B9 split/class row: {row}")
        source_count = int(row["source_bboxes"])
        crop_count = int(row["generated_crops"])
        if source_count != crop_count or crop_count < 0:
            raise ValueError(f"B9 baseline source/count mismatch: {split}/{cls}")
        baseline[(split, cls)] = crop_count
    if set(baseline) != {(s, c) for s in SPLITS for c in CLASSES}:
        raise ValueError("B9 baseline must contain all 9 split/class combinations")
    by_manifest = Counter((k[0], k[1]) for k in original)
    for k, count in baseline.items():
        if by_manifest[k] != count:
            raise ValueError(f"B9 manifest/baseline mismatch at {k}: {by_manifest[k]} != {count}")
    return original, baseline


def scan_dataset(dataset: Path) -> dict:
    if not dataset.is_dir():
        raise FileNotFoundError(f"Missing B9 dataset: {dataset}")
    found = {}
    for split in SPLITS:
        for cls in CLASSES:
            folder = dataset / split / cls
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing split/class folder: {folder}")
            for image in folder.iterdir():
                if image.is_file() and image.suffix.lower() in EXTS:
                    k = key_for(split, cls, image.name)
                    if k in found:
                        raise ValueError(f"Case-insensitive duplicate image: {image}")
                    found[k] = image
    # Guard against accidental extra split/class directories and misplaced images.
    for split in SPLITS:
        unknown = [p for p in (dataset / split).iterdir()
                   if p.is_dir() and p.name not in CLASSES]
        if unknown:
            raise ValueError(f"Unexpected class folders: {unknown}")
    return found


def load_user_decisions(path: Path | None, manifest: dict) -> dict:
    if path is None:
        return {}
    rows = read_csv(path, {"split", "class_name", "crop_file", "decision"})
    result = {}
    for row in rows:
        decision = row["decision"].strip().upper()
        if not decision:
            continue
        if decision not in ALL_DECISIONS:
            raise ValueError(f"Unknown decision {decision}; allowed: {sorted(ALL_DECISIONS)}")
        k = key_for(row["split"].strip(), row["class_name"].strip(), row["crop_file"].strip())
        if k not in manifest:
            raise ValueError(f"Decision references a crop not in B9: {k}")
        if k in result:
            raise ValueError(f"Duplicate decision record: {k}")
        result[k] = {"decision": decision, "correct_class": row.get("correct_class", "").strip(),
                     "review_note": row.get("review_note", "").strip()}
    return result


def reconcile(manifest: dict, found: dict, user_decisions: dict) -> tuple[list[dict], list[dict]]:
    # Detection of same file moved to a different class inside the SAME split.
    by_split_name = defaultdict(list)
    for k in found:
        by_split_name[(k[0], k[2])].append(k)
    by_name_all = defaultdict(list)
    for k in found:
        by_name_all[k[2]].append(k)
    audit = []
    claimed_current = set()
    for k, original in sorted(manifest.items()):
        split, cls, filename = k
        if k in found:
            actual = k
            state = "PRESENT"
        else:
            same_split = by_split_name[(split, filename)]
            if len(same_split) > 1:
                raise ValueError(f"Ambiguous reclass image {split}/{filename}")
            actual = same_split[0] if same_split else None
            state = "RECLASSIFIED" if actual else "REMOVED"
        if actual is None and by_name_all[filename]:
            raise ValueError(f"Potential split leakage: {split}/{filename} now under {by_name_all[filename]}")
        if actual is not None:
            claimed_current.add(actual)
        override = user_decisions.get(k)
        if state == "PRESENT":
            final = "KEEP"
            if override and override["decision"] != "KEEP":
                raise ValueError(f"Decision contradicts current file (still present): {k}")
        elif state == "RECLASSIFIED":
            final = "RECLASSIFY"
            if override and override["decision"] != "RECLASSIFY":
                raise ValueError(f"Decision contradicts moved file: {k}")
            if override and override["correct_class"] and override["correct_class"] != actual[1]:
                raise ValueError(f"Correct class differs from physical path: {k}")
        else:
            final = "REMOVED_UNSPECIFIED"
            if override:
                if override["decision"] not in DECISIONS_REMOVED:
                    raise ValueError(f"Missing file cannot be marked {override['decision']}: {k}")
                final = override["decision"]
        audit.append({
            "split": split, "original_class": cls, "crop_file": original["crop_file"],
            "current_class": actual[1] if actual else "", "file_state": state,
            "decision": final, "review_note": override["review_note"] if override else "",
            "source_image": original.get("source_image", ""),
            "source_label": original.get("source_label", ""),
            "bbox_index": original.get("bbox_index", ""),
        })
    untracked = []
    for k in sorted(set(found) - claimed_current):
        untracked.append({"split": k[0], "class_name": k[1], "crop_file": found[k].name,
                          "full_path": str(found[k])})
    return audit, untracked


def make_figures(path: Path, rows: list[dict], decisions: Counter) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = path / "figures"
    figures.mkdir()
    # 9 groups: exact B9 before vs file-system after.
    labels = [f"{s.upper()}\n{c.replace('_', ' ')}" for s in SPLITS for c in CLASSES]
    xs = list(range(9))
    before = [int(r["before"]) for r in rows]
    after = [int(r["after"]) for r in rows]
    fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
    ax.bar([i - .19 for i in xs], before, width=.37, label="B9 before", color="#7b9dc4")
    ax.bar([i + .19 for i in xs], after, width=.37, label="B10 current", color="#1c9767")
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_ylabel("Crop image count")
    ax.set_title("B10 | Before (B9 CSV) vs After (current folders)")
    ax.legend()
    fig.savefig(figures / "class_before_after.png", dpi=160, facecolor="white")
    plt.close(fig)

    removed = [int(r["removed"]) for r in rows]
    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    bars = ax.bar(xs, removed, color="#d97757")
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_title("B10 | Removed crops by original split/class")
    ax.set_ylabel("Number removed")
    for bar, value in zip(bars, removed):
        ax.text(bar.get_x() + bar.get_width() / 2, max(0, value), str(value),
                va="bottom", ha="center")
    fig.savefig(figures / "removed_by_split_class.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    order = ["KEEP", "RECLASSIFY", "REMOVE_BLUR", "REMOVE_BAD_CROP",
             "REMOVE_WRONG_OBJECT", "REMOVED_UNSPECIFIED"]
    bars = ax.barh(order[::-1], [decisions[k] for k in order[::-1]], color="#3d8d7b")
    for bar in bars:
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                str(int(bar.get_width())), va="center")
    ax.set_title("B10 | Review actions (unrecorded removals stay unspecified)")
    ax.set_xlabel("Crops")
    fig.savefig(figures / "review_decisions.png", dpi=160, facecolor="white")
    plt.close(fig)


def report_results(args: argparse.Namespace):
    dataset = args.dataset
    b9_report = resolve_b9_report(args.reports, args.b9_report, dataset)
    manifest, baseline = load_baseline(b9_report)
    found = scan_dataset(dataset)
    user_decisions = load_user_decisions(args.decisions, manifest)
    audit, untracked = reconcile(manifest, found, user_decisions)
    if untracked and args.apply:
        raise ValueError(f"Cannot finalize: {len(untracked)} untracked images (see --dry-run report)")

    baseline_counts = Counter((k[0], k[1]) for k in manifest)
    current_counts = Counter((k[0], k[1]) for k in found)
    moved = Counter((r["split"], r["original_class"]) for r in audit
                    if r["file_state"] == "RECLASSIFIED")
    deleted = Counter((r["split"], r["original_class"]) for r in audit
                      if r["file_state"] == "REMOVED")
    per_class = []
    for split in SPLITS:
        for cls in CLASSES:
            b = baseline[(split, cls)]
            a = current_counts[(split, cls)]
            per_class.append({
                "split": split, "class_name": cls, "before": b, "after": a,
                "removed": deleted[(split, cls)],
                "reclassified_out": moved[(split, cls)],
                "net_change": a - b,
                "retention_pct": round(100 * a / b, 2) if b else 0.0,
            })
    split_rows = []
    for split in SPLITS:
        group = [x for x in per_class if x["split"] == split]
        b, a = sum(r["before"] for r in group), sum(r["after"] for r in group)
        split_rows.append({"split": split, "before": b, "after": a,
                           "removed": sum(r["removed"] for r in group),
                           "reclassified": sum(r["reclassified_out"] for r in group),
                           "retention_pct": round(100 * a / b, 2) if b else 0.0})
    decision_counts = Counter(r["decision"] for r in audit)
    state_counts = Counter(r["file_state"] for r in audit)

    kind = "final" if args.apply else "preview"
    report = args.reports / f"10_classification_review_{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report.mkdir(parents=True, exist_ok=False)
    fields = ["split", "original_class", "crop_file", "current_class", "file_state",
              "decision", "review_note", "source_image", "source_label", "bbox_index"]
    write_csv(report / "full_review_audit.csv", fields, audit)
    write_csv(report / "class_before_after.csv",
              ["split", "class_name", "before", "after", "removed", "reclassified_out",
               "net_change", "retention_pct"], per_class)
    write_csv(report / "split_before_after.csv",
              ["split", "before", "after", "removed", "reclassified", "retention_pct"], split_rows)
    write_csv(report / "removed_images.csv", fields,
              [r for r in audit if r["file_state"] == "REMOVED"])
    write_csv(report / "reclassified_images.csv", fields,
              [r for r in audit if r["file_state"] == "RECLASSIFIED"])
    write_csv(report / "untracked_images.csv",
              ["split", "class_name", "crop_file", "full_path"], untracked)
    # Template includes ONLY exceptions. Leave decision blank if unknown.
    edit_template = [{"split": r["split"], "class_name": r["original_class"],
                      "crop_file": r["crop_file"],
                      "decision": "RECLASSIFY" if r["file_state"] == "RECLASSIFIED" else "",
                      "correct_class": r["current_class"], "review_note": ""}
                     for r in audit if r["file_state"] != "PRESENT"]
    write_csv(report / "review_decisions_template.csv",
              ["split", "class_name", "crop_file", "decision", "correct_class", "review_note"],
              edit_template)
    stats = {
        "step": "B10", "mode": kind.upper(), "audit_type": "B9 vs current filesystem",
        "source_b9_dataset": str(dataset.resolve()), "baseline_b9_report": str(b9_report.resolve()),
        "current_files_scanned": len(found), "baseline_files": len(manifest),
        "state_counts": dict(state_counts), "decision_counts": dict(decision_counts),
        "untracked_files": len(untracked), "class_summary": per_class,
        "split_summary": split_rows,
        "review_reasons_complete": decision_counts["REMOVED_UNSPECIFIED"] == 0,
        "source_dataset_modified_by_b10": False,
        "note": "Manual deletions happened before this script. Unknown reasons are never inferred.",
    }
    (report / "validation.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (report / "HOW_TO_REVIEW_B10.txt").write_text(
        "B10 MANUAL CLASSIFICATION REVIEW / HOW TO REVIEW\n"
        "================================================\n\n"
        "OBJECTIVE: compare B9 official crop_manifest.csv + split_class_statistics.csv "
        "against the existing crop folders after manual inspection/deletion.\n"
        "SOURCE B9: " + str(b9_report) + "\n"
        "DATASET: " + str(dataset) + "\n\n"
        "THE REVIEW CRITERIA (HUMAN DECISION, NOT AUTO-INFERRED)\n"
        "KEEP: Image is a recognizable example of its assigned class, useful for training.\n"
        "REMOVE_BLUR: Severe motion/out-of-focus blur; class features cannot be identified.\n"
        "REMOVE_BAD_CROP: Relevant object is severely cut off, crop targets wrong area, "
        "or lacks sufficient object information.\n"
        "REMOVE_WRONG_OBJECT: Crop shows another object or background rather than the coconut class.\n"
        "RECLASSIFY: The object is valid but belongs to another of the three classes. "
        "Move it ONLY between class folders within the SAME split.\n\n"
        "SPECIAL CASE: direct deletion already happened. A missing file has status "
        "REMOVED_UNSPECIFIED until the reviewer supplies its real reason. "
        "Never claim blur/wrong-object counts without a documented decision.\n\n"
        "PROCEDURE\n"
        "1. Open class_before_after.csv and split_before_after.csv for before/after counts.\n"
        "2. Open figures/class_before_after.png and figures/removed_by_split_class.png.\n"
        "3. Open removed_images.csv and full_review_audit.csv to trace every original B9 crop.\n"
        "4. To record reasons, edit review_decisions_template.csv: choose one of "
        "REMOVE_BLUR / REMOVE_BAD_CROP / REMOVE_WRONG_OBJECT for missing images. "
        "Do NOT invent reasons you cannot recall.\n"
        "5. For reclassifications, ensure the actual image is in the selected new class "
        "folder of the SAME train/val/test split, record RECLASSIFY + correct_class.\n"
        "6. Rerun with --decisions <edited_csv> --dry-run; then --apply to finalize reports.\n"
        "7. B10 reads only; no B9 image is copied, removed, or moved by this script.\n"
        "8. Keep B9 original reports and B10 final reports to support thesis defense.\n"
        "9. No augmentation in B10. If needed, augment TRAIN only in a subsequent step.\n\n"
        "INTERPRETATION FOR THESIS\n"
        "Before = B9 official manifest counts; After = physically existing image files.\n"
        "Removed = missing original images (excluding within-split moves).\n"
        "Retention % = After / Before * 100.\n"
        "A missing image does NOT automatically reveal why it was deleted.\n",
        encoding="utf-8",
    )
    make_figures(report, per_class, decision_counts)
    return stats, report


def main():
    parser = argparse.ArgumentParser(description="B10 manual classification cleanup statistics")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Generate preview report only")
    mode.add_argument("--apply", action="store_true", help="Generate FINAL report; does not touch images")
    parser.add_argument("--dataset", type=Path,
                        default=Path("data/classification/processed/dataset_crops_from_b5b6"))
    parser.add_argument("--b9-report", type=Path, default=None,
                        help="Official B9 APPLY report folder; auto-select matching latest if omitted")
    parser.add_argument("--decisions", type=Path, default=None,
                        help="Optional CSV manually documenting deletion reasons/reclassification")
    parser.add_argument("--reports", type=Path, default=Path("reports/data_processing"))
    args = parser.parse_args()
    stats, report = report_results(args)
    print("\n=== B10 CLASSIFICATION MANUAL REVIEW AUDIT: PASSED ===")
    print("Mode:", "FINAL REPORT" if args.apply else "DRY-RUN / PREVIEW")
    for summary in stats["split_summary"]:
        print(f'{summary["split"].upper():5}: crops {summary["before"]} -> {summary["after"]} | '
              f'removed={summary["removed"]} | reclassified={summary["reclassified"]}')
        for cls in CLASSES:
            row = next(r for r in stats["class_summary"]
                       if r["split"] == summary["split"] and r["class_name"] == cls)
            print(f'       {cls}: {row["before"]} -> {row["after"]} | removed={row["removed"]}')
    print("TOTAL:", stats["baseline_files"], "->", stats["current_files_scanned"])
    print("Review actions:", stats["decision_counts"])
    if stats["decision_counts"].get("REMOVED_UNSPECIFIED", 0):
        print("WARNING: Deleted-image reasons were not recorded and cannot be inferred.")
    if stats["untracked_files"]:
        print("WARNING: Untracked image files:", stats["untracked_files"])
    print("CSV + JSON + PNG + HOW_TO_REVIEW:", report.resolve())
    print("B9 images + previous datasets: UNCHANGED")


if __name__ == "__main__":
    main()
