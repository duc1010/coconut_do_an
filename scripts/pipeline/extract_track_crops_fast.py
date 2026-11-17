"""Frame-exact, time-stratified crop sampling for one-command Coconut V3.

Important:
- Reuses the ONE-BASED tracking frames from run_deepsort.py.
- Skips Kalman-only predicted boxes.
- Keeps at most N diverse observations per local ID, avoiding classification of
  tens of thousands of redundant adjacent frames.
- Never changes tracking.csv or original MP4.
- Writes a V2-compatible crop_settings.json and crop_index.csv for the existing
  classify_track_crops.py and Global Re-ID steps.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INDEX_COLUMNS = ["frame", "time_seconds", "track_id", "x1", "y1", "x2", "y2", "crop_width", "crop_height", "image_path"]


def fullpath(x):
    p = Path(x)
    return p if p.is_absolute() else ROOT / p


def sample_tracks(csv_path: Path, cap_per_track: int, max_frames: int = 0):
    grouped = defaultdict(dict)
    stats = {"tracking_rows": 0, "kalman_only_skipped": 0, "bad_tracking_rows_skipped": 0,
             "confirmed_rows": 0, "duplicate_track_frame_skipped": 0}
    with csv_path.open('r', newline='', encoding='utf-8-sig') as f:
        rd = csv.DictReader(f)
        required = {'frame', 'time_seconds', 'track_id', 'x1', 'y1', 'x2', 'y2', 'missed_frames', 'predicted'}
        missing = required - set(rd.fieldnames or [])
        if missing:
            raise ValueError(f"Missing tracking CSV columns: {sorted(missing)}")
        for r in rd:
            stats['tracking_rows'] += 1
            try:
                fr, tid = int(r['frame']), int(r['track_id'])
                if fr < 1 or (max_frames and fr > max_frames):
                    continue
                if r['predicted'].strip().lower() != 'false' or int(r['missed_frames']) != 0:
                    stats['kalman_only_skipped'] += 1
                    continue
                nums = [float(r[c]) for c in ('x1', 'y1', 'x2', 'y2')]
                if not all(map(math.isfinite, nums)) or nums[2] <= nums[0] or nums[3] <= nums[1]:
                    stats['bad_tracking_rows_skipped'] += 1
                    continue
                if fr in grouped[tid]:
                    stats['duplicate_track_frame_skipped'] += 1
                    existing = grouped[tid][fr]
                    area_old = (float(existing['x2'])-float(existing['x1'])) * (float(existing['y2'])-float(existing['y1']))
                    area_new = (nums[2]-nums[0])*(nums[3]-nums[1])
                    if area_new > area_old:
                        grouped[tid][fr] = r
                else:
                    grouped[tid][fr] = r
                    stats['confirmed_rows'] += 1
            except (ValueError, TypeError, KeyError):
                stats['bad_tracking_rows_skipped'] += 1
    chosen = defaultdict(list)
    per_id = []
    for tid, entries in sorted(grouped.items()):
        samples = [entries[fr] for fr in sorted(entries)]
        original = len(samples)
        if cap_per_track == 0 or original <= cap_per_track:
            selected = samples
        else:
            # Time-stratified sampling; within each temporal segment choose the
            # strongest-size bbox near its middle to reduce heavily clipped boxes.
            selected = []
            for j in range(cap_per_track):
                lo = (j * original) // cap_per_track
                hi = ((j + 1) * original) // cap_per_track
                seg = samples[lo:hi]
                center = len(seg)//2
                radius = max(1, len(seg)//4)
                subset = seg[max(0,center-radius): min(len(seg),center+radius+1)]
                def rank(row):
                    w = float(row['x2']) - float(row['x1'])
                    h = float(row['y2']) - float(row['y1'])
                    return w*h
                selected.append(max(subset, key=rank))
        for row in selected:
            chosen[int(row['frame'])].append(row)
        per_id.append({'track_id':tid, 'original_confirmed_observations':original,
                       'selected_observations':len(selected)})
    return chosen, stats, per_id


def square_crop_b9(bgr: np.ndarray, rect, size: int):
    H, W = bgr.shape[:2]
    x1, y1, x2, y2 = rect
    cx, cy = (x1+x2)/2, (y1+y2)/2
    side = max(x2-x1, y2-y1) * 1.2
    if not math.isfinite(side) or side < 1:
        return None
    s = max(1, int(round(side)))
    xx1, yy1 = int(round(cx-s/2)), int(round(cy-s/2))
    xx2, yy2 = xx1+s, yy1+s
    ax, ay, bx, by = max(xx1,0), max(yy1,0), min(xx2,W), min(yy2,H)
    if bx <= ax or by <= ay:
        return None
    canvas = np.full((s,s,3), 114, dtype=np.uint8)
    canvas[ay-yy1:ay-yy1+by-ay, ax-xx1:ax-xx1+bx-ax] = bgr[ay:by,ax:bx]
    if s != size:
        canvas = cv2.resize(canvas,(size,size),interpolation=cv2.INTER_LANCZOS4)
    return canvas


def run_extract_fast(video, tracks, output, max_frames=0, max_crops_per_track=8, size=1080):
    vid, trk, out = fullpath(video), fullpath(tracks), fullpath(output)
    if not vid.is_file() or not trk.is_file():
        raise FileNotFoundError(f"Input missing: {vid}, {trk}")
    if max_frames < 0 or max_crops_per_track < 0 or size < 64:
        raise ValueError("max_frames/max_crops_per_track must be >=0 and size >=64")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty crop folder: {out}")
    selected_by_frame, stats, per_id = sample_tracks(trk, max_crops_per_track, max_frames)
    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot decode video: {vid}")
    out.mkdir(parents=True, exist_ok=True)
    saved, invalid, frame_no = 0, 0, 0
    last_selected = max(selected_by_frame, default=0)
    end_frame = min(last_selected, max_frames) if max_frames else last_selected
    idx = out / 'crop_index.csv'
    try:
        with idx.open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
            writer.writeheader()
            while frame_no < end_frame:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_no += 1  # run_deepsort.py uses 1-based CSV frames
                H,W=frame.shape[:2]
                for r in selected_by_frame.get(frame_no, ()): 
                    tid=int(r['track_id'])
                    try:
                        x1, y1, x2, y2 = (float(r[k]) for k in ('x1','y1','x2','y2'))
                        xyxy=(max(0,min(W,x1)),max(0,min(H,y1)),max(0,min(W,x2)),max(0,min(H,y2)))
                        crop=square_crop_b9(frame,xyxy,size)
                        if crop is None:
                            invalid+=1
                            continue
                        sub=out/f'ID_{tid:05d}'
                        sub.mkdir(exist_ok=True)
                        jpg=sub/f'frame_{frame_no:06d}.jpg'
                        if not cv2.imwrite(str(jpg),crop,[cv2.IMWRITE_JPEG_QUALITY,92]):
                            raise RuntimeError(f"Unable to write crop: {jpg}")
                        writer.writerow({'frame':frame_no,'time_seconds':r['time_seconds'],
                                         'track_id':tid,'x1':round(xyxy[0],2), 'y1':round(xyxy[1],2),
                                         'x2':round(xyxy[2],2), 'y2':round(xyxy[3],2),
                                         'crop_width':size, 'crop_height':size,
                                         'image_path':jpg.relative_to(out).as_posix()})
                        saved+=1
                    except (ValueError, OverflowError):
                        invalid+=1
    finally:
        cap.release()
    # Preserve exact V2 alignment schema so global_reid_yield.py can verify it.
    settings={
        'schema_version':'frame_aligned_v2', 'sampling_version':'time_stratified_fast_v3',
        'source_video':str(vid),'tracking_csv':str(trk), 'track_frame_base':1,
        'crop_mode':'square_b9','square_size':size,
        'max_crops_per_track':max_crops_per_track, 'frames_decoded':frame_no,
        'source_confirmed_rows':stats['confirmed_rows'],'source_track_ids':len(per_id),
        'selected_rows':sum(r['selected_observations'] for r in per_id),
        'crops_saved':saved,'skipped_invalid_bbox_or_outside_frame':invalid,
        'skipped_tracking_prediction_rows':stats['kalman_only_skipped'],
        'notes':'Crop 1.2x square; 1-based frames; 0 means all crops for research ablation.'
    }
    (out/'crop_settings.json').write_text(json.dumps(settings,indent=2,ensure_ascii=False),encoding='utf-8')
    with (out/'sampled_tracks.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['track_id','original_confirmed_observations','selected_observations'])
        writer.writeheader();writer.writerows(per_id)
    print(f"FAST CROP COMPLETE | tracks={len(per_id)} | original={stats['confirmed_rows']} "
          f"| selected={settings['selected_rows']} | saved={saved} | invalid={invalid} | decoded_frames={frame_no}",flush=True)
    print(f"CROP INDEX: {idx}",flush=True)
    return settings


def main():
    p=argparse.ArgumentParser(description='Fast 1-based, time-stratified track crops')
    p.add_argument('--video',required=True)
    p.add_argument('--tracks',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--max-crops-per-track',type=int,default=8,help='8 by default; 0=all observed crops')
    p.add_argument('--size',type=int,default=1080)
    a=p.parse_args()
    run_extract_fast(a.video,a.tracks,a.output,a.max_frames,a.max_crops_per_track,a.size)

if __name__=='__main__':
    main()
