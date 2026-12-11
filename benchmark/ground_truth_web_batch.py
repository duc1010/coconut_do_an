"""Evaluate local CoconutVision V4 through its real HTTP upload/worker API.
Preserves source videos and Web History. Copies compact result evidence next
to each input. Review-only clips are processed but excluded from count metrics.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import time
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = "http://127.0.0.1:8000"
CLASSES = ("mature", "young", "flower")
KEYS = ("mature_coconut_unique", "young_coconut_unique", "coconut_flower_structures_unique")
OUTPUT = "V4_output"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def counts_from_folder(folder):
    # Only complete, unambiguous names; REVIEW clips never inferred from suffixes.
    name = re.sub(r"\s+", "", folder.name.lower())
    if (folder / "NOTE.txt").exists():
        return None
    if not re.fullmatch(r"(?:\d+(?:mature|young|flower))+", name):
        return None
    counts = {c: 0 for c in CLASSES}
    seen = set()
    for number, label in re.findall(r"(\d+)(mature|young|flower)", name):
        if label in seen:
            return None
        counts[label] = int(number)
        seen.add(label)
    return counts


def scan(root):
    # Only direct input MP4s, never recursively scan output artifacts.
    for folder in sorted(root.iterdir(), key=lambda x: x.name.lower()):
        if not folder.is_dir():
            continue
        videos = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
        if len(videos) != 1:
            yield folder, None, None, f"expected 1 input MP4, found {len(videos)}"
        elif videos[0].stem != folder.name:
            yield folder, None, None, "input filename does not match folder name"
        else:
            yield folder, videos[0], counts_from_folder(folder), ""


def get(session, path):
    response = session.get(BASE + path, timeout=60)
    response.raise_for_status()
    return response.json()


def expected_profile(session):
    data = get(session, "/api/model-profile")
    p = data["profile"]
    if (p["pipeline"]["revision"] != "v4-web-023"
        or p["detection"]["model"] != "yolov8s_refined"
        or p["classification"]["model"] != "mobilenet_v2"
        or p["detection"]["image_size"] != 768
        or p["classification"]["image_size"] != 768
        or p["detection"]["batch"] != 8
        or p["classification"]["batch"] != 4
        or p["detection"]["confidence"] != .35
        or p["reid"]["similarity_threshold"] != .75
        or p["reid"]["min_crops"] != 1
        or p["reid"]["class_threshold"] != 0.0
        or p["bunch_context"]["enabled"]):
        raise RuntimeError("Unexpected Web model profile; refusing to mix configurations")
    hashes = {k: sha256(ROOT / p[k]["weights"]) for k in ("detection", "classification")}
    return data, hashes


def duration(job):
    if job.get("started_at") and job.get("finished_at"):
        return (datetime.fromisoformat(job["finished_at"]) -
                datetime.fromisoformat(job["started_at"])).total_seconds()
    return None


def copy_evidence(jid, dest, include_gallery=False):
    run = ROOT / "outputs" / "pipeline_v3" / jid
    upload = ROOT / "outputs" / "web" / "uploads" / jid
    final = run / "final_results"
    if not final.is_dir():
        raise RuntimeError(f"Local Docker output directory missing: {final}")
    video = final / "browser_result.mp4"
    if not video.is_file():
        video = final / "result_global_reid.mp4"
    if not video.is_file():
        raise RuntimeError("Rendered video missing")
    shutil.copy2(video, dest / "result.mp4")
    # Preserve tables, audit files, model provenance and logs. Avoid duplicating
    # raw/detection/annotated frame directories (still available in Web).
    for source, name in ((final, "final_results"), (run, "run_metadata"),
                         (run / "tracking", "tracking"), (upload, "execution")):
        target = dest / name
        target.mkdir(exist_ok=True)
        if source.is_dir():
            for f in source.iterdir():
                if f.is_file() and f.suffix.lower() in (".csv", ".json", ".log"):
                    shutil.copy2(f, target / f.name)
    for name in ("high_similarity_pairs", "uncertain_pairs"):
        source = final / name
        if source.is_dir():
            target = dest / "final_results" / name
            target.mkdir(exist_ok=True)
            for f in source.rglob("*.csv"):
                out = target / f.relative_to(source)
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out)
    gallery = final / "global_id_images"
    if gallery.is_dir():
        target = dest / "final_results" / "global_id_images"
        target.mkdir(exist_ok=True)
        for f in gallery.glob("*.csv"):
            shutil.copy2(f, target / f.name)
        if include_gallery:
            shutil.copytree(gallery, target, dirs_exist_ok=True)
    return str(run)


def evaluate_case(session, folder, video, gt, profile, hashes, timeout, min_free, include_gallery, compact_history=False):
    dest = folder / OUTPUT
    dest.mkdir(exist_ok=True)
    statefile = dest / "submission.json"
    identity = dict(video_sha256=sha256(video), profile_sha256=profile["profile_sha256"],
                    checkpoint_sha256=hashes)
    if statefile.is_file():
        state = read_json(statefile)
        if state.get("identity") != identity:
            raise RuntimeError(f"Input/profile changed for {folder.name}; preserve and rename its V4_output before a new experiment")
        jid = state.get("job_id")
        if not jid:
            raise RuntimeError(f"Uncertain previous submission for {folder.name}; check Web History before resubmitting")
    else:
        free = shutil.disk_usage(ROOT).free / 1024**3
        if free < min_free:
            raise RuntimeError(f"Disk free {free:.2f} GiB below safety floor {min_free:.2f} GiB")
        if video.stat().st_size > 500 * 1024**2:
            raise RuntimeError(f"Input exceeds default Web upload limit: {video}")
        state = dict(identity=identity, job_id=None, status="submitting")
        write_json(statefile, state)
        # No automatic retry on uncertain POST: avoid duplicate Web jobs.
        with video.open("rb") as f:
            r = session.post(BASE + "/api/jobs",
                files={"file": (video.name, f, "video/mp4")},
                data={"profile_sha256": profile["profile_sha256"],
                      "confidence": "0.35", "bunch_context": "false"},
                timeout=(15, 300))
        r.raise_for_status()
        job = r.json()
        jid = job["id"]
        state.update(job_id=jid, status=job["status"])
        write_json(statefile, state)
    if not re.fullmatch(r"web_[a-f0-9]{32}", jid):
        raise RuntimeError("Invalid saved job ID")
    print(f"  Job: {jid} | http://localhost:5173/detection?job={jid}", flush=True)
    deadline = time.monotonic() + timeout
    last = None
    while True:
        job = get(session, "/api/jobs/" + jid)
        stage = (job["status"], job.get("stage"))
        if stage != last:
            print(" ", *stage, flush=True)
            last = stage
        if job["status"] in ("completed", "failed"):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Job still active after polling timeout: {jid}; rerun to resume")
        time.sleep(3)
    write_json(dest / "job.json", job)
    state["status"] = job["status"]
    write_json(statefile, state)
    row = dict(folder=folder.name, video=video.name, job_id=jid, status=job["status"],
               label_status="folder_label" if gt is not None else "review_required",
               web_url=f"http://localhost:5173/detection?job={jid}",
               job_seconds=duration(job), error=job.get("error") or "")
    for c in CLASSES:
        row["gt_"+c] = gt[c] if gt is not None else None
    if job["status"] == "failed":
        log = ROOT / "outputs" / "web" / "uploads" / jid / "worker.log"
        if log.is_file():
            shutil.copy2(log, dest / "worker.log")
        return row
    model = job.get("model") or {}
    execution = model.get("execution") or {}
    if (model.get("profile_sha256") != profile["profile_sha256"]
        or model.get("target_scope_mode") != "automatic_full_frame"
        or execution.get("status") != "verified"
        or any(execution.get(k, {}).get("sha256") != hashes[k] for k in hashes)):
        raise RuntimeError(f"Job {jid} has unverified profile or checkpoint hashes; not scored")
    # Resource writer runs after the completed status. Wait briefly for its file.
    resource = ROOT / "outputs" / "web" / "uploads" / jid / "resource_summary.json"
    for _ in range(5):
        if resource.is_file():
            break
        time.sleep(1)
    result = get(session, "/api/jobs/" + jid + "/results")
    write_json(dest / "api_results.json", result)
    if compact_history:
        from benchmark.compact_web_history import compact_job
        compact = compact_job(ROOT / "outputs" / "pipeline_v3" / jid)
        write_json(dest / "preview_compaction.json", compact)
        print(f"  Preview compression saved {compact['saved_bytes']/1024**2:.1f} MiB (original dimensions kept)", flush=True)
    row["original_output"] = copy_evidence(jid, dest, include_gallery)
    summary = result["summary"]
    pred = {c: int(summary[k]) for c, k in zip(CLASSES, KEYS)}
    processing = result["processing"]
    seconds = float(processing["stage_seconds"]["total"])
    row.update(frames=int(processing["decoded_frames"]), pipeline_seconds=seconds,
               pipeline_fps=int(processing["decoded_frames"]) / seconds if seconds > 0 else None,
               uncertain=int(summary["uncertain_global_ids"]),
               peak_rss_bytes=result.get("resources", {}).get("peak_sampled_rss_bytes"),
               peak_device_vram_bytes=result.get("resources", {}).get("peak_sampled_gpu_device_memory_bytes"),
               pipeline_source_sha256=execution.get("pipeline_source_sha256"))
    for c in CLASSES:
        row["pred_"+c] = pred[c]
        row["abs_error_"+c] = abs(pred[c] - gt[c]) if gt is not None else None
    row["pred_fruit_total"] = pred["mature"] + pred["young"]
    row["gt_fruit_total"] = gt["mature"] + gt["young"] if gt is not None else None
    row["abs_error_fruit_total"] = (abs(row["pred_fruit_total"] - row["gt_fruit_total"])
                                    if gt is not None else None)
    write_json(dest / "count_evaluation.json", row)
    print(f"  Counts: GT={gt} predicted={pred} uncertain={row['uncertain']}", flush=True)
    return row


def write_reports(root, rows, manifest):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    if fields:
        path = root / "V4_batch_results.csv"
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(path)
    valid = [r for r in rows if r.get("status") == "completed" and r.get("label_status") == "folder_label"
             and r.get("pred_mature") is not None]
    source_hashes = sorted({r.get("pipeline_source_sha256") or "missing" for r in valid})
    metrics = {"completed": sum(r.get("status") == "completed" for r in rows),
               "scored_videos": len(valid),
               "review_only_completed": sum(r.get("status") == "completed" and r.get("label_status") == "review_required" for r in rows),
               "profile": manifest,
               "pipeline_source_hashes": source_hashes,
               "note": "Folder counts are user-supplied reference labels, not independently verified. Flowers are separate from fruit totals; uncertain predictions are not assigned to a stage. MAE/RMSE over videos, not identity or detection accuracy."}
    if len(source_hashes) > 1 or "missing" in source_hashes:
        metrics["warning"] = "Mixed or missing pipeline source fingerprints; do not aggregate as one controlled experiment."
    elif valid:
        for c in (*CLASSES, "fruit_total"):
            errors = [r["pred_"+c] - r["gt_"+c] for r in valid]
            metrics[c] = {"MAE": sum(abs(e) for e in errors)/len(errors),
                          "RMSE": math.sqrt(sum(e*e for e in errors)/len(errors)),
                          "bias": sum(errors)/len(errors),
                          "ground_truth_total": sum(r["gt_"+c] for r in valid),
                          "predicted_total": sum(r["pred_"+c] for r in valid)}
    write_json(root / "V4_count_metrics.json", metrics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"data"/"Ground Truth video MP4")
    p.add_argument("--list", action="store_true", help="Preview inputs and folder labels without any upload")
    p.add_argument("--limit", type=int, default=0, help="Optional maximum number of video jobs in this invocation")
    p.add_argument("--timeout", type=int, default=7200, help="Polling timeout per video in seconds")
    p.add_argument("--min-free-gib", type=float, default=5.0, help="Disk safety floor before each new upload; not a guarantee of sufficient space")
    p.add_argument("--include-gallery", action="store_true", help="Also copy Global ID gallery images/HTML")
    p.add_argument("--compact-history", action="store_true", help="Lossy JPEG compression of completed job previews at original dimensions; preserves Web History, original video, crops and metrics")
    a = p.parse_args()
    if a.limit < 0 or a.timeout < 1 or a.min_free_gib < 1:
        p.error("Invalid limit, timeout or disk safety floor")
    root = a.root.resolve()
    if not root.is_dir():
        p.error(f"Missing root: {root}")
    cases = list(scan(root))
    for folder, video, gt, error in cases:
        print(f"{folder.name}: {error or (str(gt) if gt is not None else 'REVIEW ONLY')} ", flush=True)
    if a.list:
        return
    import requests
    with requests.Session() as session:
        health = get(session, "/health")
        if not health.get("worker_online") or health.get("database") != "connected":
            p.error("Docker Web worker/database is not ready")
        profile, hashes = expected_profile(session)
        manifest = dict(profile_sha256=profile["profile_sha256"], profile=profile["profile"], checkpoint_sha256=hashes)
        rows = []
        done = 0
        for folder, video, gt, error in cases:
            if error:
                rows.append(dict(folder=folder.name, status="skipped", error=error))
                continue
            # Keep rows from completed jobs on resume; no re-upload for known jobs.
            if a.limit and done >= a.limit:
                break
            print(f"\n=== {folder.name} ===", flush=True)
            try:
                row = evaluate_case(session, folder, video, gt, profile, hashes,
                                    a.timeout, a.min_free_gib, a.include_gallery, a.compact_history)
            except Exception as exc:
                print(f"STOP: {exc}", flush=True)
                write_reports(root, rows, manifest)
                raise
            rows.append(row)
            done += 1
            write_reports(root, rows, manifest)
        write_reports(root, rows, manifest)
        print(f"\nResults: {root / 'V4_batch_results.csv'}")
        print(f"Metrics: {root / 'V4_count_metrics.json'}")


if __name__ == "__main__":
    main()
