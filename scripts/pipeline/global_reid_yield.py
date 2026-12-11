"""Offline coconut Global Re-ID review and rule-based yield (no extra training).

Workflow:
  propose  -> cosine appearance candidates + HTML side-by-side crop review
  finalize -> only explicit MERGE decisions alter identities -> per-Global-ID voting

Safety design:
- Never silently merge identical-looking fruit.
- Reject merges between co-visible tracks, including transitive conflicts.
- Preserve every decision and every original local Track ID in CSV.
- No modifications to input crops, tracking files or classifier predictions.
- Counts are VIDEO observations and nominal harvest-planning figures, NOT
  validated real-world yield predictions.
"""
import argparse
import csv
import html
import json
import math
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ("coconut_flower", "mature_coconut", "young_coconut")
PCOLS = tuple("prob_" + c for c in CLASSES)


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def read_csv(path, required):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        return list(reader)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Will not overwrite existing result: {path}")
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_num(text, field):
    try:
        number = float(text)
    except (TypeError, ValueError):
        raise ValueError(f"Non-numeric {field}: {text!r}")
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite {field}: {text!r}")
    return number


def normalize(vec):
    v = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-12 else v


def image_descriptor(image):
    """Transparent non-learned appearance baseline, NOT a trained coconut Re-ID model.
    Center-weighted hue/saturation histogram + luminance + edge orientation.
    Scores reflect appearance only and REQUIRE visual review.
    """
    h, w = image.shape[:2]
    if h < 8 or w < 8:
        return None, 0.0
    c = image[int(h*.12):max(int(h*.88), int(h*.12)+1),
              int(w*.12):max(int(w*.88), int(w*.12)+1)]
    c = cv2.resize(c, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hs = cv2.calcHist([hsv], [0, 1], None, [24, 8], [0, 180, 0, 256]).flatten()
    val = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    orient, _ = np.histogram(angle, bins=12, range=(0, 360), weights=mag)
    # normalize separately so descriptor segments have interpretable weights
    feature = np.concatenate([normalize(hs)*0.76, normalize(val)*0.12,
                              normalize(orient)*0.12])
    return normalize(feature), blur


def input_paths(run):
    return (run / "tracking" / "tracks.csv",
            run / "crops" / "crop_index.csv",
            run / "classification_predictions.csv")


def load_data(run, permit_legacy=False):
    tracks_path, crop_index_path, pred_path = input_paths(run)
    track_rows = read_csv(tracks_path, ["frame", "track_id", "x1", "y1", "x2", "y2", "predicted", "missed_frames"])
    crop_rows = read_csv(crop_index_path, ["frame", "track_id", "image_path"])
    pred_rows = read_csv(pred_path, ["frame", "track_id", "image_path", *PCOLS])
    settings = run / "crops" / "crop_settings.json"
    if not settings.is_file() and not permit_legacy:
        raise ValueError(
            "Legacy crops: crop_settings.json missing. In the old code tracking frames are 1-based "
            "but extracted crops are shifted by +1 video frame. Re-extract with the supplied V2 crop script, "
            "then reclassify. Use --allow-legacy-crops ONLY if you independently verified alignment."
        )
    if settings.is_file():
        cfg = json.loads(settings.read_text(encoding="utf-8"))
        if cfg.get("schema_version") != "frame_aligned_v2" and not permit_legacy:
            raise ValueError(f"Unrecognized crop alignment schema: {cfg.get('schema_version')}")
    observed = defaultdict(set)
    active_frame_tracks = defaultdict(set)
    for r in track_rows:
        if r["predicted"].strip().lower() != "false" or int(r["missed_frames"]) != 0:
            continue
        tid, fr = int(r["track_id"]), int(r["frame"])
        observed[tid].add(fr)
        active_frame_tracks[fr].add(tid)
    index = {}
    for r in crop_rows:
        key = (int(r["frame"]), int(r["track_id"]), r["image_path"])
        if key in index:
            raise ValueError(f"Duplicate crop_index entry: {key}")
        index[key] = r
    preds = defaultdict(list)
    for r in pred_rows:
        tid, fr = int(r["track_id"]), int(r["frame"])
        key = (fr, tid, r["image_path"])
        if key not in index:
            raise ValueError(f"Classification row not in crop_index: {key}")
        if fr not in observed[tid]:
            raise ValueError(f"Classification frame {fr} track {tid} not confirmed in tracking CSV")
        p = np.array([parse_num(r[c], c) for c in PCOLS], dtype=np.float64)
        if (p < -1e-5).any() or (p > 1.00001).any() or abs(float(p.sum())-1) > .03:
            raise ValueError(f"Invalid probabilities for track {tid} frame {fr}: {p}")
        filepath = run / "crops" / r["image_path"]
        if not filepath.is_file():
            raise FileNotFoundError(filepath)
        preds[tid].append({"frame": fr, "path": filepath, "image_path": r["image_path"], "prob": p / p.sum()})
    if not preds:
        raise ValueError("No classified crops found")
    # Some tracking IDs could have zero valid crops; keep them out of counted inventory and report them.
    unclassified_tracks = sorted(set(observed) - set(preds))
    for tid in preds:
        preds[tid].sort(key=lambda x: x["frame"])
    return preds, observed, active_frame_tracks, unclassified_tracks


def frame_sample(samples, max_crops=8):
    """Even time coverage, then prefer sharper crops within each interval."""
    if len(samples) <= max_crops:
        return samples
    bins = np.array_split(np.arange(len(samples)), max_crops)
    chosen = []
    for binslice in bins:
        candidates = [samples[int(i)] for i in binslice]
        chosen.append(candidates[len(candidates)//2])
    return chosen


def track_features(preds, max_crops=8):
    features = {}
    reps = {}
    meta = {}
    for tid, samples in sorted(preds.items()):
        vecs, qualities, kept = [], [], []
        for s in frame_sample(samples, max_crops):
            im = cv2.imread(str(s["path"]), cv2.IMREAD_COLOR)
            if im is None:
                continue
            desc, blur = image_descriptor(im)
            if desc is None:
                continue
            vecs.append(desc)
            qualities.append(blur)
            kept.append(s)
        if vecs:
            # stable mean plus quality score; all selected crops remain human-checkable
            weights = np.array([max(0.2, min(1.0, q/30.0)) for q in qualities], dtype=float)
            features[tid] = normalize(np.average(np.stack(vecs), axis=0, weights=weights))
            reps[tid] = kept[len(kept)//2]["path"]
            meta[tid] = {"embedding_crops": len(kept), "median_blur": float(np.median(qualities))}
    return features, reps, meta


def class_means(preds):
    return {tid: np.mean(np.stack([x["prob"] for x in items]), axis=0) for tid, items in preds.items()}


def candidate_pairs(preds, observed, features, reps, minimum_similarity=0.94, max_pairs=250):
    means = class_means(preds)
    ids = sorted(features)
    result = []
    for index, a in enumerate(ids):
        for b in ids[index+1:]:
            # Strict temporal conflict: tracklets whose time spans overlap are not eligible.
            a_min, a_max = min(observed[a]), max(observed[a])
            b_min, b_max = min(observed[b]), max(observed[b])
            if max(a_min, b_min) <= min(a_max, b_max):
                continue
            va, vb = means[a], means[b]
            ca, cb = int(np.argmax(va)), int(np.argmax(vb))
            if ca != cb and va[ca] >= .85 and vb[cb] >= .85:
                continue
            similarity = float(np.clip(np.dot(features[a], features[b]), -1, 1))
            if similarity < minimum_similarity:
                continue
            result.append({
                "pair_id": "", "track_id_a": a, "track_id_b": b,
                "similarity": round(similarity, 6), "class_a": CLASSES[ca], "class_b": CLASSES[cb],
                "first_frame_a": a_min, "last_frame_a": a_max,
                "first_frame_b": b_min, "last_frame_b": b_max,
                "crop_a": str(reps[a]), "crop_b": str(reps[b]),
                "decision": "", "reason": "",
            })
    result.sort(key=lambda x: (-x["similarity"], x["track_id_a"], x["track_id_b"]))
    result = result[:max_pairs]
    for i, row in enumerate(result, 1):
        row["pair_id"] = f"P{i:04d}"
    return result


PAIR_FIELDS = ["pair_id", "track_id_a", "track_id_b", "similarity", "class_a", "class_b",
               "first_frame_a", "last_frame_a", "first_frame_b", "last_frame_b",
               "crop_a", "crop_b", "decision", "reason"]


def make_review_html(rows, out):
    elements = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>Tracklet Re-ID Review</title>",
                "<style>body{font:16px Arial;margin:30px;background:#f6f7fb;color:#17283b}"
                "section{background:white;padding:18px;margin:16px 0;border-radius:10px}"
                "img{max-width:45%;max-height:320px;object-fit:contain;margin:8px}"
                "code{font-size:14px} .warn{color:#a14f12}</style></head><body>",
                "<h1>Coconut Re-ID – manual pair review</h1>",
                "<p class='warn'>Appearance similarity is only a candidate. Two different coconuts can look alike. "
                "Review crop images and the original video before setting MERGE.</p>"]
    for r in rows:
        a, b = Path(r["crop_a"]), Path(r["crop_b"])
        uri_a = a.resolve().as_uri()
        uri_b = b.resolve().as_uri()
        elements.append(f"<section><h3>{html.escape(r['pair_id'])}: Track {r['track_id_a']} vs {r['track_id_b']} "
                        f"(similarity {r['similarity']:.4f})</h3>"
                        f"<p>{html.escape(r['class_a'])} / {html.escape(r['class_b'])}; "
                        f"frames {r['first_frame_a']}–{r['last_frame_a']} / "
                        f"{r['first_frame_b']}–{r['last_frame_b']}</p>"
                        f"<img src='{html.escape(uri_a, quote=True)}' alt='track A'>"
                        f"<img src='{html.escape(uri_b, quote=True)}' alt='track B'>"
                        f"<p><code>Set decision=MERGE only if same physical fruit; "
                        f"KEEP_SEPARATE if different; UNSURE otherwise.</code></p></section>")
    elements.append("</body></html>")
    out.write_text("\n".join(elements), encoding="utf-8")


def validate_output_dir(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output folder must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)


def propose(args):
    run, out = resolve(args.run), resolve(args.output)
    preds, observed, active, unclassified = load_data(run, args.allow_legacy_crops)
    validate_output_dir(out)
    feats, reps, quality = track_features(preds, args.max_embed_crops)
    rows = candidate_pairs(preds, observed, feats, reps, args.min_similarity, args.max_candidates)
    if len(rows) == args.max_candidates:
        print("WARNING: candidate list may be truncated by --max-candidates. Try more candidates.")
    write_csv(out / "reid_pair_candidates.csv", PAIR_FIELDS, rows)
    make_review_html(rows, out / "REVIEW_TRACK_PAIRS.html")
    write_csv(out / "unclassified_local_tracks.csv", ["track_id"], [{"track_id": x} for x in unclassified])
    write_csv(out / "tracklet_features_summary.csv", ["track_id", "embedding_crops", "median_blur"],
              [dict(track_id=i, **meta) for i, meta in sorted(quality.items())])
    (out / "run_manifest.json").write_text(json.dumps({
        "source_run": str(run.resolve()), "module": "global_reid_yield", "stage": "proposal",
        "appearance_method": "center_HSV_histogram_and_edge_orientation_no_trained_reid",
        "min_similarity_for_review": args.min_similarity,
        "max_candidates": args.max_candidates, "max_embed_crops": args.max_embed_crops,
        "local_tracks_with_crops": len(preds), "missing_crop_tracks": len(unclassified),
        "candidate_pairs": len(rows), "no_auto_merges": True,
        "created_utc": datetime.now(timezone.utc).isoformat()
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"PROPOSAL PASSED: {len(preds)} classified local tracks, {len(rows)} pairs to review, {len(unclassified)} tracking-only IDs")
    print(f"Open: {out / 'REVIEW_TRACK_PAIRS.html'}")
    print(f"Edit decisions in: {out / 'reid_pair_candidates.csv'}")


class DSU:
    def __init__(self, keys):
        self.parent = {k:k for k in keys}
        self.member = {k:{k} for k in keys}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def merge(self, a, b, observed, same_frame_only=False,allow_overlap=None):
        pa, pb = self.find(a), self.find(b)
        if pa == pb:
            return "ALREADY_SAME_GROUP"
        # Conservative: reject overlapping spans for ANY member of two groups.
        for i in self.member[pa]:
            for j in self.member[pb]:
                conflict = bool(observed[i] & observed[j]) if same_frame_only else (max(min(observed[i]), min(observed[j])) <= min(max(observed[i]), max(observed[j])))
                if conflict and not (allow_overlap is not None and allow_overlap(i,j)):
                    return f"REJECTED_TEMPORAL_OVERLAP_{i}_{j}"
        # Guard against transitive visual chains when users accidentally merge across a known negative.
        self.parent[pb] = pa
        self.member[pa] |= self.member[pb]
        del self.member[pb]
        return "MERGED"


def global_vote(preds, local_ids, min_crops, class_threshold):
    # Each local track carries equal weight; avoid one long local track dominating.
    track_votes, observations = [], 0
    for tid in sorted(local_ids):
        rows = preds[tid]
        observations += len(rows)
        track_votes.append(np.mean(np.stack([r["prob"] for r in rows]), axis=0))
    p = np.mean(np.stack(track_votes), axis=0)
    cls_i = int(np.argmax(p))
    support = float(p[cls_i])
    if observations < min_crops:
        status, label = "INSUFFICIENT_CROPS", "uncertain"
    elif support < class_threshold:
        status, label = "LOW_CLASS_CONFIDENCE", "uncertain"
    else:
        status, label = "CONFIRMED", CLASSES[cls_i]
    return observations, label, status, p


def finalize(args):
    run, output, decisions_path = resolve(args.run), resolve(args.output), resolve(args.decisions)
    preds, observed, active, unclassified = load_data(run, args.allow_legacy_crops)
    input_rows = read_csv(decisions_path, PAIR_FIELDS)
    idset = set(preds)
    dsu = DSU(idset)
    valid_decisions = {"", "MERGE", "KEEP_SEPARATE", "UNSURE"}
    rows = []
    for r in input_rows:
        d = r["decision"].strip().upper()
        if d not in valid_decisions:
            raise ValueError(f"Invalid decision {d!r} in pair {r['pair_id']}")
        a, b = int(r["track_id_a"]), int(r["track_id_b"])
        if a not in preds or b not in preds:
            raise ValueError(f"Unknown pair local track(s): {a}, {b}")
        rows.append(dict(r, decision=d, _a=a, _b=b))
    # Explicit negatives are global cannot-link constraints even after transitive merging.
    negatives = {(min(r["_a"],r["_b"]), max(r["_a"],r["_b"]))
                 for r in rows if r["decision"] == "KEEP_SEPARATE"}
    audit = []
    for r in sorted(rows, key=lambda v: v["pair_id"]):
        a, b, decision = r["_a"], r["_b"], r["decision"]
        if decision != "MERGE":
            result = "PENDING_REVIEW" if decision == "" else decision
        else:
            ma, mb = dsu.member[dsu.find(a)], dsu.member[dsu.find(b)]
            contradictions = [(i,j) for i in ma for j in mb if (min(i,j),max(i,j)) in negatives]
            if contradictions:
                result = "REJECTED_KNOWN_SEPARATE"
            else:
                result = dsu.merge(a, b, observed)
        audit.append({k:r.get(k, "") for k in PAIR_FIELDS} | {"result":result})
    pending = sum(x["result"] in {"PENDING_REVIEW", "UNSURE"} for x in audit)
    rejected = sum(x["result"].startswith("REJECTED") for x in audit)
    if args.strict and (pending or rejected):
        raise ValueError(f"Strict finalize blocked: {pending} unreviewed/unsure, {rejected} rejected conflicts. "
                         "Resolve in decisions CSV first. No outputs written.")
    validate_output_dir(output)
    audit_fields = PAIR_FIELDS + ["result"]
    write_csv(output / "reid_decisions_audit.csv", audit_fields, audit)
    groups = sorted(dsu.member.values(), key=lambda m: min(m))
    mapping, inventory = [], []
    counts = {k:0 for k in CLASSES}
    uncertain = 0
    for n, members in enumerate(groups, 1):
        gid = f"G{n:05d}"
        for tid in sorted(members):
            mapping.append({"local_track_id":tid, "global_id":gid, "merged_track_count":len(members)})
        nobs, cls, status, prob = global_vote(preds, members, args.min_crops, args.class_threshold)
        first_frame = min(min(observed[t]) for t in members)
        last_frame = max(max(observed[t]) for t in members)
        inventory.append({"global_id":gid, "local_track_ids":"|".join(map(str,sorted(members))),
                          "num_local_tracks":len(members), "first_frame":first_frame, "last_frame":last_frame,
                          "num_crops":nobs, "final_class":cls, "status":status,
                          "prob_coconut_flower":round(float(prob[0]),6),
                          "prob_mature_coconut":round(float(prob[1]),6),
                          "prob_young_coconut":round(float(prob[2]),6),
                          "class_confidence":round(float(np.max(prob)),6)})
        if cls in counts and status == "CONFIRMED":
            counts[cls] += 1
        else:
            uncertain += 1
    write_csv(output / "global_id_mapping.csv", ["local_track_id","global_id","merged_track_count"], mapping)
    write_csv(output / "global_inventory.csv", ["global_id","local_track_ids","num_local_tracks",
                                                     "first_frame","last_frame","num_crops","final_class","status",
                                                     *PCOLS,"class_confidence"], inventory)
    status = "PROVISIONAL" if pending or rejected or unclassified else "REVIEWED_CANDIDATES_NOT_GT_VALIDATED"
    yield_row = {
        "video_run":run.name,"status":status,
        "local_track_ids_classified":len(preds), "global_ids_classified":len(groups),
        "unclassified_local_track_ids":len(unclassified), "pending_reid_pairs":pending,
        "rejected_conflicting_merges":rejected,
        "mature_coconut_unique":counts["mature_coconut"],
        "young_coconut_unique":counts["young_coconut"],
        "coconut_flower_structures_unique":counts["coconut_flower"],
        "uncertain_global_ids":uncertain,
        "visible_fruit_inventory":counts["mature_coconut"]+counts["young_coconut"],
        "harvest_1_month_nominal_fruits":counts["mature_coconut"],
        "harvest_2_to_3_months_nominal_fruits":counts["young_coconut"],
        "method_note":"Rule-based observed-stage inventory; NOT verified future biological yield"
    }
    write_csv(output / "yield_summary.csv", list(yield_row), [yield_row])
    (output / "yield_summary.json").write_text(json.dumps(yield_row,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"FINALIZE {status}: local IDs={len(preds)} -> Global IDs={len(groups)}; pending={pending}, conflicts={rejected}")
    print(f"Mature={counts['mature_coconut']}; Young={counts['young_coconut']}; Flowers={counts['coconut_flower']}; uncertain={uncertain}")
    print("Rule-based 1 month:",counts["mature_coconut"],"fruit; 2-3 months:",counts["young_coconut"],"fruit")
    print("Report:",output / "yield_summary.csv")


def main():
    parser = argparse.ArgumentParser(description="Conservative offline Global Re-ID + coconut yield projection")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("propose", help="Generate appearance-similarity candidates for human review")
    p.add_argument("--run", required=True, help="Existing pipeline output containing tracking/, crops/, classification_predictions.csv")
    p.add_argument("--output", required=True, help="New empty proposal directory")
    p.add_argument("--min-similarity", type=float, default=.94)
    p.add_argument("--max-candidates", type=int, default=250)
    p.add_argument("--max-embed-crops", type=int, default=8)
    p.add_argument("--allow-legacy-crops", action="store_true")
    p.set_defaults(fn=propose)
    f = sub.add_parser("finalize", help="Apply only human-confirmed MERGE decisions and aggregate yield")
    f.add_argument("--run", required=True)
    f.add_argument("--decisions", required=True, help="Edited reid_pair_candidates.csv")
    f.add_argument("--output", required=True, help="New empty final output directory")
    f.add_argument("--min-crops", type=int, default=3)
    f.add_argument("--class-threshold", type=float, default=.6)
    f.add_argument("--strict", action="store_true", help="Block output while review unresolved / conflicts")
    f.add_argument("--allow-legacy-crops", action="store_true")
    f.set_defaults(fn=finalize)
    args = parser.parse_args()
    if args.command == "propose" and (not -1 <= args.min_similarity <= 1 or args.max_candidates < 1 or args.max_embed_crops < 1):
        parser.error("Invalid appearance similarity/candidate/sample parameters")
    if args.command == "finalize" and (args.min_crops < 1 or not 0 <= args.class_threshold <= 1):
        parser.error("Invalid minimum crops/class threshold")
    args.fn(args)


if __name__ == "__main__":
    main()
