"""Automatic similarity-threshold Global Re-ID, no human decisions at inference.

Reuses aligned V2 tracking/crops/classification. Baseline appearance is the
center HSV + edge descriptor implemented in global_reid_yield.py; similarity is
cosine similarity, not a probability of physical identity.

Grouping policy: iterate every candidate edge with similarity >= threshold,
strongest first. Merge complete groups only when ALL cross-group tracklet pairs
exceed threshold, their observed time spans do not intersect, and there is no
strong contradictory three-class prediction. This prevents transitive A--B--C
chaining and physically impossible co-visible merges. All source data remain
untouched; outputs are created in a new empty directory.
"""
import argparse
import csv
import html
import json
import math
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .global_reid_yield import (
    CLASSES, PCOLS, DSU, class_means, global_vote, load_data, resolve,
    track_features, validate_output_dir, write_csv,
)

PAIR_FIELDS = ["track_id_a", "track_id_b", "similarity", "class_a", "class_b",
               "first_frame_a", "last_frame_a", "first_frame_b", "last_frame_b",
               "crop_a", "crop_b", "decision", "reason"]


def overlap(span_a, span_b):
    return max(span_a[0], span_b[0]) <= min(span_a[1], span_b[1])


def strong_conflict(means, a, b, minimum_confidence=.85):
    pa, pb = means[a], means[b]
    return (int(pa.argmax()) != int(pb.argmax()) and
            float(pa.max()) >= minimum_confidence and
            float(pb.max()) >= minimum_confidence)


def automatic_groups(features, observed, means, threshold=.90, spatial=None, deep=None, deep_threshold=.82, relaxed=False, balanced=False, background=None, duplicate_overlap=None):
    """Return merged groups, ALL high-similarity edges and reason-coded decisions.

    Full pairwise association, no top-250 clipping. Keeps a conservative
    complete-link requirement, including after transitive candidate connections.
    """
    if balanced:
        from .balanced_reid import associate
        return associate(features, observed, means, threshold, spatial, deep,background=background,duplicate_overlap=duplicate_overlap)
    ids = sorted(features)
    dsu = DSU(ids)
    if not ids:
        return dsu, [], Counter(), np.empty((0, 0)), ids
    feature_matrix = np.stack([features[x] for x in ids])
    sims = np.clip(feature_matrix @ feature_matrix.T, -1, 1)
    idx = {tid: i for i, tid in enumerate(ids)}
    spans = {tid: (min(observed[tid]), max(observed[tid])) for tid in ids}
    high_edges = [(float(sims[i, j]), ids[i], ids[j])
                  for i in range(len(ids)) for j in range(i + 1, len(ids))
                  if float(sims[i, j]) >= threshold - 1e-8]
    high_edges.sort(key=lambda x: (-x[0], x[1], x[2]))
    decisions, status_counts = [], Counter()
    # Reject close competing candidates when both are temporally plausible,
    # but overlap one another: cannot both be the same fruit.
    plausible_edges={}
    if not relaxed and spatial is not None and deep is not None:
        for score,a,b in high_edges:
            if overlap(spans[a],spans[b]) or strong_conflict(means,a,b):continue
            i,j=sorted((a,b),key=lambda t:spans[t][0])
            if i not in deep or j not in deep or float(deep[i]@deep[j])<deep_threshold or not spatial(i,j):continue
            plausible_edges.setdefault(a,[]).append((b,score))
            plausible_edges.setdefault(b,[]).append((a,score))
    def ambiguous(a,b,score):
        return any(c!=b and overlap(spans[b],spans[c]) and s>=score-.025
                   for c,s in plausible_edges.get(a,[]))
    for score, a, b in high_edges:
        pa, pb = dsu.find(a), dsu.find(b)
        if pa == pb:
            result = "ALREADY_SAME_GLOBAL_ID"
        else:
            ma, mb = dsu.member[pa], dsu.member[pb]
            # New mode: actual observed frame intersection, including all
            # members of both groups. Interleaved non-overlapping observations
            # are allowed. The edge's appearance threshold still applies.
            incompatible_time = any(
                bool(observed[i] & observed[j]) if relaxed else overlap(spans[i], spans[j])
                for i in ma for j in mb)
            incompatible_class = not relaxed and any(strong_conflict(means, i, j) for i in ma for j in mb)
            too_different = not relaxed and any(float(sims[idx[i], idx[j]]) < threshold - 1e-8
                                for i in ma for j in mb)
            ordered=sorted(ma|mb,key=lambda t:spans[t][0])
            spatial_conflict=not relaxed and spatial is not None and any(not spatial(i,j) for i,j in zip(ordered,ordered[1:]))
            deep_conflict=not relaxed and deep is not None and any(i not in deep or j not in deep or float(deep[i]@deep[j])<deep_threshold for i in ma for j in mb)
            if incompatible_time:
                result = "BLOCKED_SAME_FRAME" if relaxed else "BLOCKED_TEMPORAL_OVERLAP"
            elif incompatible_class:
                result = "BLOCKED_CLASS_CONFLICT"
            elif not relaxed and (ambiguous(a,b,score) or ambiguous(b,a,score)):
                result = "BLOCKED_AMBIGUOUS_MATCH"
            elif spatial_conflict:
                result = "BLOCKED_SPATIAL_MOTION"
            elif deep_conflict:
                result = "BLOCKED_DEEP_FEATURE"
            elif too_different:
                result = "BLOCKED_GROUP_SIMILARITY"
            else:
                outcome = dsu.merge(a, b, observed, same_frame_only=relaxed)
                if outcome != "MERGED":
                    raise RuntimeError(f"Unexpected merge result for {a},{b}: {outcome}")
                result = "AUTO_MERGED"
        status_counts[result] += 1
        ca, cb = int(means[a].argmax()), int(means[b].argmax())
        decisions.append({
            "track_id_a": a, "track_id_b": b,
            "similarity": round(score, 6), "class_a": CLASSES[ca], "class_b": CLASSES[cb],
            "first_frame_a": spans[a][0], "last_frame_a": spans[a][1],
            "first_frame_b": spans[b][0], "last_frame_b": spans[b][1],
            "crop_a": "", "crop_b": "", "decision": result,
            "reason": "cosine_threshold_and_observed_same_frame_only" if relaxed else ("HSV_edge_deep_motion_and_ambiguity_guards" if spatial is not None else "cosine_similarity_threshold_automatic_with_group_constraints"),
        })
    return dsu, decisions, status_counts, sims, ids


def make_html(items, out, title, limit=60):
    sections = ["<!doctype html><html lang='vi'><meta charset='utf-8'>",
                "<title>Re-ID similarity evidence</title>",
                "<style>body{font:15px Arial;background:#f5f6fa;color:#18283c;margin:26px}"
                "article{background:white;padding:16px;border-radius:10px;margin:14px 0}"
                "img{width:45%;max-height:320px;object-fit:contain;margin:5px}"
                "small{color:#666}</style>", f"<h1>{html.escape(title)}</h1>",
                "<p>Cosine similarity tu histogram mau/canh; khong phai xac suat cung mot trai. "
                "Chi hien mot phan cap dau danh sach; CSV luu day du.</p>"]
    for r in items[:limit]:
        ia, ib = Path(r["crop_a"]), Path(r["crop_b"])
        sections.append(f"<article><b>ID {r['track_id_a']} ↔ {r['track_id_b']}</b> &nbsp; "
                        f"similarity={float(r['similarity']):.4f} &nbsp; {html.escape(r['decision'])}<br>"
                        f"<small>{html.escape(r['class_a'])} vs {html.escape(r['class_b'])}</small><div>"
                        f"<img src='{html.escape(ia.resolve().as_uri(), quote=True)}'>"
                        f"<img src='{html.escape(ib.resolve().as_uri(), quote=True)}'></div></article>")
    sections.append("</html>")
    out.write_text("\n".join(sections), encoding="utf-8")


def run_auto(args):
    run, out = resolve(args.run), resolve(args.output)
    if not run.is_dir():
        raise FileNotFoundError(run)
    if run.resolve() == out.resolve() or run.resolve() in out.resolve().parents:
        # The intended final output IS typically a subdir of the run. It is safe,
        # provided it isn't any required source input directory.
        if out.resolve() in {run.resolve(), (run / 'crops').resolve(),
                             (run / 'tracking').resolve()}:
            raise ValueError("Do not use source run/crops/tracking as output")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output folder must be empty: {out}")
    print(f"AUTO GLOBAL RE-ID | similarity >= {args.min_similarity:.2f} | no manual review", flush=True)
    print("Loading classified tracklets and computing appearance features...", flush=True)
    preds, observed, active, unclassified = load_data(run, args.allow_legacy_crops)
    feats, reps, quality = track_features(preds, args.max_embed_crops)
    means = class_means(preds)
    spatial=deep=None
    revisit=None
    duplicate_overlap=None
    balanced = getattr(args,"balanced_v4",False)
    scene_consensus = getattr(args,"scene_consensus",False)
    relaxed = getattr(args,"relaxed_reid",False) or balanced
    if getattr(args,"stable_v4",False) and (not relaxed or balanced):
        from collections import defaultdict
        from scripts.pipeline.stable_tracking import endpoint_ok
        from .global_reid_yield import read_csv,normalize
        tracks=defaultdict(list)
        for row in read_csv(run/"tracking"/"tracks.csv",["track_id","frame"]):
            tracks[int(row["track_id"])].append(row)
        for seq in tracks.values():seq.sort(key=lambda r:int(r["frame"]))
        motion={int(k):v for k,v in json.loads((run/"tracking"/"camera_motion.json").read_text()).items()}
        if getattr(args,"repair_duplicate_overlap",False):
            from .duplicate_tracklets import DuplicateOverlap
            duplicate_overlap=DuplicateOverlap(tracks,motion=motion,sparse=getattr(args,"repair_sparse_overlap",False),bracketed=getattr(args,"repair_bracketed_overlap",False))
        if (getattr(args,"scene_reid",False) and not balanced) or scene_consensus:
            from .scene_reid import SceneRevisit
            revisit=SceneRevisit(run,tracks,preds,background_only=scene_consensus)
        if balanced:
            from .balanced_reid import continuity
            spatial=lambda i,j:continuity(tracks[i],tracks[j],motion)
        else:
            spatial=lambda i,j:endpoint_ok(tracks[i][-1],tracks[j][0],motion,45) or (revisit is not None and revisit(i,j))
        vectors=defaultdict(list)
        for row in json.loads((run/"deep_embeddings.json").read_text()):
            vectors[int(row["track_id"])].append(np.asarray(row["embedding"],dtype=np.float32))
        deep={k:normalize(np.mean(v,axis=0)) for k,v in vectors.items() if len(v)>=(1 if balanced else 3)}
    dsu, pairs, totals, sim_matrix, ids = automatic_groups(
        feats, observed, means, args.min_similarity,spatial,deep,getattr(args,'deep_similarity',.82),relaxed=relaxed,balanced=balanced,background=revisit if scene_consensus else None,duplicate_overlap=duplicate_overlap)
    # Tracklets with no usable appearance descriptor remain separate Global IDs.
    groups = [set(x) for x in dsu.member.values()]
    groups += [{tid} for tid in sorted(set(preds) - set(feats))]
    groups.sort(key=lambda members: min(members))
    validate_output_dir(out)
    if duplicate_overlap is not None:
        (out/'duplicate_overlap_audit.json').write_text(json.dumps(list(duplicate_overlap.audit.values()),indent=2),encoding='utf-8')
    if revisit is not None:
        (out/"scene_reid_audit.json").write_text(json.dumps(list(revisit.audit.values()),indent=2),encoding="utf-8")
    (out / 'duplicate_groups').mkdir()
    (out / 'uncertain_pairs').mkdir()
    (out / 'high_similarity_pairs').mkdir()
    for r in pairs:
        r['crop_a'] = str(reps[r['track_id_a']])
        r['crop_b'] = str(reps[r['track_id_b']])
    write_csv(out / 'high_similarity_pairs' / 'all_pairs_ge_threshold.csv', PAIR_FIELDS, pairs)
    accepted = [r for r in pairs if r['decision'] == 'AUTO_MERGED']
    blocked = [r for r in pairs if r['decision'].startswith('BLOCKED_')]
    write_csv(out / 'automatic_merges.csv', PAIR_FIELDS, accepted)
    write_csv(out / 'uncertain_pairs' / 'high_similarity_not_merged.csv', PAIR_FIELDS, blocked)
    make_html(pairs, out / 'high_similarity_pairs' / 'TOP_PAIRS.html',
              'Tat ca ung vien similarity cao (sap theo diem)')
    make_html(blocked, out / 'uncertain_pairs' / 'TOP_NOT_MERGED.html',
              'Cac cap giong nhau nhung khong duoc gop')
    color_audit={}
    if getattr(args,"legacy_brown_filter",False):
        from scripts.pipeline.foreground_filter import young_color_conflict
        from .global_reid_yield import read_csv
        color_audit={int(r["track_id"]):r for r in read_csv(run/"tracking"/"foreground_track_filter.csv",["track_id","decision"])}
    coverage=getattr(args,"min_global_frame_ratio",0.)
    numbered_groups=list(enumerate(groups,1))
    coverage_audit=[]
    if coverage>0:
        from .global_frame_coverage import coverage_filter,FIELDS
        meta=json.loads((run/"video_metadata.json").read_text(encoding="utf-8"))
        numbered_groups,coverage_audit=coverage_filter(groups,observed,meta["decoded_frames"],coverage)
        write_csv(out/"global_frame_coverage_audit.csv",FIELDS,coverage_audit)
        print(f"GLOBAL COVERAGE: retained {len(numbered_groups)}/{len(groups)} at {coverage:.2%}",flush=True)
    mapping, inventory, group_rows = [], [], []
    maturity_audit=[]
    if getattr(args,"maturity_evidence",False):
        from .maturity_evidence import quality_index,quality_weighted_vote
        from .global_reid_yield import read_csv
        quality_index_rows=quality_index(read_csv(run/"crops"/"crop_quality.csv",["track_id","frame","quality_score","x1","y1","x2","y2"]))
    color_conflicts=0
    counts = {key: 0 for key in CLASSES}
    uncertain = 0
    duplicate_groups = 0
    for n, group in numbered_groups:
        gid = f"G{n:05d}"
        members = sorted(group)
        for tid in members:
            mapping.append({"local_track_id": tid, "global_id": gid,
                            "merged_track_count": len(group)})
        obs, label, status, p = global_vote(preds, members, args.min_crops, args.class_threshold)
        if getattr(args,"maturity_evidence",False):
            raw_p=p.copy();raw_label=label;raw_count=obs
            obs,label,status,p,crop_audit=quality_weighted_vote(preds,members,quality_index_rows,args.min_crops,args.class_threshold)
            maturity_audit.append(dict(global_id=gid,local_track_ids=members,raw_class=raw_label,raw_crop_count=raw_count,raw_probabilities=dict(zip(CLASSES,map(float,raw_p))),weighted_class=label,unique_crop_frames=obs,weighted_probabilities=dict(zip(CLASSES,map(float,p))),crops=crop_audit))
        if relaxed and status == "CONFIRMED" and float(np.max(p)) < .60:
            # Keep the winning label and retain an explicit low-score audit flag.
            status = "CONFIRMED_LOW_CONFIDENCE"
        if any(t not in feats for t in members):
            # Low-appearance coverage is flagged separately, but classification
            # can still vote if enough crops exist.
            status = status if status != 'CONFIRMED' else 'CONFIRMED_NO_REID_FEATURE'
        if color_audit and (label=="young_coconut" or not status.startswith("CONFIRMED")) and young_color_conflict(members,color_audit):
            label,status="uncertain","COLOR_CONFLICT"
            color_conflicts+=1
        if status.startswith('CONFIRMED') and label in counts:
            counts[label] += 1
        else:
            uncertain += 1
        inv = {
            'global_id': gid, 'local_track_ids': '|'.join(map(str, members)),
            'num_local_tracks': len(group),
            'first_frame': min(min(observed[t]) for t in members),
            'last_frame': max(max(observed[t]) for t in members),
            'num_crops': obs, 'final_class': label, 'status': status,
            'prob_coconut_flower': round(float(p[0]), 6),
            'prob_mature_coconut': round(float(p[1]), 6),
            'prob_young_coconut': round(float(p[2]), 6),
            'class_confidence': round(float(np.max(p)), 6),
        }
        inventory.append(inv)
        if len(group) > 1:
            duplicate_groups += 1
            folder = out / 'duplicate_groups' / gid
            folder.mkdir()
            chosen = max(members, key=lambda tid: (
                quality.get(tid, {}).get('median_blur', -1), len(preds[tid])))
            shutil.copy2(reps[chosen], folder / 'representative.jpg')
            write_csv(folder / 'members.csv',
                      ['global_id', 'local_track_id', 'first_frame', 'last_frame',
                       'total_crops', 'source_representative_crop'],
                      [{'global_id': gid, 'local_track_id': tid,
                        'first_frame': min(observed[tid]), 'last_frame': max(observed[tid]),
                        'total_crops': len(preds[tid]),
                        'source_representative_crop': str(reps[tid])}
                       for tid in members])
            group_rows.append({'global_id': gid, 'local_track_ids': inv['local_track_ids'],
                               'num_tracks': len(group), 'representative_image': str(folder / 'representative.jpg')})
    write_csv(out / 'duplicate_groups' / 'duplicate_group_index.csv',
              ['global_id', 'local_track_ids', 'num_tracks', 'representative_image'], group_rows)
    write_csv(out / 'global_id_mapping.csv', ['local_track_id', 'global_id', 'merged_track_count'], mapping)
    if getattr(args,'maturity_evidence',False):
        (out/'maturity_vote_audit.json').write_text(json.dumps(maturity_audit,indent=2),encoding='utf-8')
    write_csv(out / 'global_inventory.csv',
              ['global_id', 'local_track_ids', 'num_local_tracks', 'first_frame', 'last_frame',
               'num_crops', 'final_class', 'status', *PCOLS, 'class_confidence'], inventory)
    write_csv(out / 'unclassified_local_tracks.csv', ['track_id'],
              [{'track_id': tid} for tid in unclassified])
    write_csv(out / 'unfeatured_local_tracks.csv', ['track_id'],
              [{'track_id': tid} for tid in sorted(set(preds) - set(feats))])
    yield_row = {
        'video_run': run.name,
        'status': 'AUTO_HEURISTIC_NOT_GT_VALIDATED',
        'reid_similarity_method': 'background_verified_with_duplicate_overlap_repair' if duplicate_overlap is not None else 'fused_HSV_deep_background_verified' if scene_consensus else 'fused_HSV_deep_with_local_continuity' if balanced else 'cosine_HSV_edge_observed_same_frame_guard' if relaxed else ('HSV_edge_plus_classifier_feature_and_motion_gates' if spatial is not None else 'cosine_center_HSV_histogram_edge_orientation'),
        'reid_similarity_threshold': args.min_similarity,
        'local_track_ids_classified': len(preds),
        'global_ids_classified': len(numbered_groups),
        'global_ids_before_coverage_filter': len(groups),
        'global_ids_rejected_low_coverage': len(groups)-len(numbered_groups),
        'min_global_frame_ratio': coverage,
        'auto_merges_executed': int(totals['AUTO_MERGED']),
        'high_similarity_candidate_pairs': len(pairs),
        'high_similarity_pairs_blocked': len(blocked),
        'duplicate_groups_with_2plus_tracks': duplicate_groups,
        'unclassified_local_track_ids': len(unclassified),
        'local_tracks_without_appearance_feature': len(set(preds) - set(feats)),
        'mature_coconut_unique': counts['mature_coconut'],
        'young_coconut_unique': counts['young_coconut'],
        'coconut_flower_structures_unique': counts['coconut_flower'],
        'uncertain_global_ids': uncertain,
        'color_conflict_global_ids': color_conflicts,
        'visible_fruit_inventory': counts['mature_coconut'] + counts['young_coconut'],
        'harvest_1_to_2_months_nominal_fruits': counts['mature_coconut'],
        'harvest_3_to_4_months_nominal_fruits': counts['young_coconut'],
        'harvest_5_to_6_months_nominal_fruits': '',
        'method_note': 'User-selected planning windows; not biologically validated forecast. Flower yield excluded.',
    }
    write_csv(out / 'yield_summary.csv', list(yield_row), [yield_row])
    (out / 'yield_summary.json').write_text(
        json.dumps(yield_row, indent=2, ensure_ascii=False), encoding='utf-8')
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_run': str(run), 'output': str(out),
        'threshold': args.min_similarity,
        'deep_similarity_threshold': getattr(args,'deep_similarity',.82) if deep is not None and not balanced else None,
        'scene_revisit_enabled': revisit is not None,
        'scene_verified_pairs': sum(e['verified'] for e in revisit.audit.values()) if revisit is not None else 0,
        'all_high_similarity_pairs_evaluated': len(pairs),
        'count_by_pair_result': dict(totals),
        'grouping': 'mandatory_background_verification' if scene_consensus else 'balanced_fused_continuity_with_same_frame_guard' if balanced else 'greedy_similarity_edges_with_observed_same_frame_guard' if relaxed else ('complete_link_with_motion_and_deep_gates' if spatial is not None else 'greedy_descending_complete_link_with_nonoverlap_and_class_guards'),
        'relaxed_reid': relaxed,
        'balanced_v4': balanced,
        'scene_consensus': scene_consensus,
        'repair_duplicate_overlap': duplicate_overlap is not None,
        'repair_bracketed_overlap': getattr(args,'repair_bracketed_overlap',False),
        'maturity_evidence': getattr(args,'maturity_evidence',False),
        'min_global_frame_ratio': coverage,
        'global_ids_rejected_low_coverage': len(groups)-len(numbered_groups),
        'classification_threshold': args.class_threshold,
        'classification_min_crops': args.min_crops,
        'manual_review_required': False,
        'source_files_modified': False,
        'appearance_model': 'HSV_edge_plus_'+getattr(args,'cls_model','resnet101')+'_classifier_features' if spatial is not None else 'nonlearned_HSV_edge_features',
        'limitations': [
            'Cosine descriptor similarity is NOT a probability of same physical fruit',
            'False merges and missed merges remain possible',
            ('Fused appearance and geometry are heuristic; distinct non-co-visible fruit may still merge and true matches may split' if balanced else 'Relaxed similarity chains may merge distinct fruit never co-visible; low-score argmax is not verified' if relaxed else 'Video-wide frame interval conflicts may prevent some legitimate matches'),
            'Counts require comparison against manually annotated unique fruits for validation',
            'Harvest time windows are user planning assumptions, not a validated growth model',
        ],
    }
    (out / 'run_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"AUTO FINALIZED: {len(preds)} Local IDs -> {len(numbered_groups)} Global IDs; "
          f"{int(totals['AUTO_MERGED'])} merges, {len(blocked)} blocked similar pairs", flush=True)
    print(f"Mature={counts['mature_coconut']}; Young={counts['young_coconut']}; "
          f"Flower={counts['coconut_flower']}; Uncertain={uncertain}", flush=True)
    print(f"1-2 months (assumed): {counts['mature_coconut']}; "
          f"3-4 months (assumed): {counts['young_coconut']}; "
          f"5-6 months: NOT ESTIMATED", flush=True)
    print(f"Report: {out / 'yield_summary.csv'}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description="Automatic offline Global Re-ID (no manual review)")
    p.add_argument('--run', required=True, help='Existing V2 run with tracking/crops/classification files')
    p.add_argument('--output', required=True, help='Fresh output directory (never overwrites existing)')
    p.add_argument('--min-similarity', type=float, default=.90, help='Cosine appearance threshold [0,1]')
    p.add_argument('--min-crops', type=int, default=3)
    p.add_argument('--class-threshold', type=float, default=.60)
    p.add_argument('--max-embed-crops', type=int, default=8)
    p.add_argument('--allow-legacy-crops', action='store_true')
    p.add_argument('--stable-v4', action='store_true')
    p.add_argument('--relaxed-reid', action='store_true', help='Similarity edges; only actual co-visible observations block group merges')
    p.add_argument('--balanced-v4', action='store_true', help='Fused appearance and local continuity with actual-frame conflict guard')
    p.add_argument('--scene-consensus',action='store_true',help='Require background geometry for every identity merge')
    p.add_argument('--repair-duplicate-overlap',action='store_true')
    p.add_argument('--repair-sparse-overlap',action='store_true')
    p.add_argument('--repair-bracketed-overlap',action='store_true')
    p.add_argument('--maturity-evidence',action='store_true')
    p.add_argument('--min-global-frame-ratio',type=float,default=0.)
    p.add_argument('--cls-model', choices=['resnet101','mobilenet_v2'], default='resnet101')
    p.add_argument('--strict-v4-filter', action='store_true')
    p.add_argument('--legacy-brown-filter', action='store_true', help='Historical profiles only')
    p.add_argument('--scene-reid', action='store_true')
    p.add_argument('--deep-similarity', type=float, default=.82)
    a = p.parse_args()
    if not 0 <= a.min_global_frame_ratio <= 1:p.error('--min-global-frame-ratio must be in [0,1]')
    if not 0 <= a.deep_similarity <= 1:p.error('--deep-similarity must be in [0,1]')
    if not (0.0 <= a.min_similarity <= 1.0) or not math.isfinite(a.min_similarity):
        p.error('--min-similarity must be in [0,1]')
    if a.min_crops < 1 or a.max_embed_crops < 1 or not 0 <= a.class_threshold <= 1:
        p.error('Invalid min-crops/max-embed-crops/class-threshold')
    run_auto(a)


if __name__ == '__main__':
    main()
