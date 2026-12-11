"""Coconut Pipeline V3: offline frame extraction, quality-aware tracking and crops.
V1/V2 are unchanged. All identity evidence uses confirmed observations only.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRACK = ["frame", "time_seconds", "track_id", "x1", "y1", "x2", "y2", "missed_frames", "predicted"]
INDEX = ["frame", "time_seconds", "track_id", "x1", "y1", "x2", "y2", "crop_width", "crop_height", "image_path"]
PRED = ["frame", "time_seconds", "track_id", "image_path", "predicted_class", "confidence",
        "prob_coconut_flower", "prob_mature_coconut", "prob_young_coconut"]
INV = ["global_id", "local_track_ids", "num_local_tracks", "first_frame", "last_frame", "num_crops",
       "final_class", "status", *PRED[-3:], "class_confidence"]
MAP = ["local_track_id", "global_id", "merged_track_count"]
CLASSES = ["coconut_flower", "mature_coconut", "young_coconut"]
BOX = ("x1", "y1", "x2", "y2")


def path(value):
    p = Path(value).expanduser()
    return (p if p.is_absolute() else ROOT / p).resolve()


def write_csv(file, fields, rows):
    with file.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(file):
    with file.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_json(file, data):
    file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def imread(file):
    img = cv2.imdecode(np.fromfile(str(file), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot decode extracted image: {file}")
    return img


def imwrite(file, img, quality=95):
    from scripts.pipeline.fast_runtime import write_image
    write_image(_imwrite_sync,file,img,quality)


def _imwrite_sync(file, img, quality=95):
    ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Cannot encode image: {file}")
    data.tofile(str(file))


def quality_metrics(img, max_side=640):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, max_side / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return (float(cv2.Laplacian(gray, cv2.CV_64F).var()), float(gray.mean()),
            float(np.mean((gray <= 5) | (gray >= 250))))


def quality_reason(metrics, args):
    blur, mean, clipped = metrics
    if args.no_quality_filter:
        return ""
    reasons = []
    if blur < args.min_blur:
        reasons.append("BLUR")
    if not args.min_mean <= mean <= args.max_mean:
        reasons.append("EXPOSURE")
    if clipped > args.max_clipped:
        reasons.append("CLIPPING")
    return "|".join(reasons)


def extract_frames(video, run, args):
    folder = run / "frames"
    folder.mkdir()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Input FPS is invalid; use a valid constant-frame-rate MP4")
    rows = []
    width = height = 0
    try:
        while not args.max_frames or len(rows) < args.max_frames:
            ok, img = cap.read()
            if not ok:
                break
            fr = len(rows) + 1
            h, w = img.shape[:2]
            if fr == 1:
                width, height = w, h
            elif (w, h) != (width, height):
                raise ValueError("Variable frame dimensions are not supported")
            file = folder / f"frame_{fr:08d}.jpg"
            metrics = quality_metrics(img)
            reason = quality_reason(metrics, args)
            if (fr - 1) % args.stride:
                reason = "|".join(x for x in (reason, "STRIDE") if x)
            imwrite(file, img, args.jpeg_quality)
            rows.append(dict(frame=fr, time_seconds=round((fr-1)/fps, 6),
                             image_path=file.relative_to(run).as_posix(),
                             blur=round(metrics[0], 4), mean=round(metrics[1], 4),
                             clipped=round(metrics[2], 6), accepted=not reason, reason=reason))
            if fr % 200 == 0:
                print(f"Extracted {fr} frames", flush=True)
    finally:
        cap.release()
    if not rows:
        raise ValueError("No readable frames in input video")
    write_csv(run/"frame_manifest.csv", list(rows[0]), rows)
    meta = dict(fps=fps, width=width, height=height, decoded_frames=len(rows),
                accepted_frames=sum(r["accepted"] for r in rows),
                rejected_frames=sum(not r["accepted"] for r in rows),
                timebase="one-based original frame index; nominal CFR timestamp",
                jpeg_quality=args.jpeg_quality)
    write_json(run/"video_metadata.json", meta)
    return rows, meta


def clip_box(rect, w, h):
    a, b, c, d = map(float, rect)
    if not all(map(math.isfinite, (a,b,c,d))):
        return None
    a, c = max(0,min(w,a)), max(0,min(w,c))
    b, d = max(0,min(h,b)), max(0,min(h,d))
    return (a,b,c,d) if c-a >= 1 and d-b >= 1 else None


def iou(a,b):
    inter = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union > 0 else 0.


def box_of(row):
    return tuple(float(row[k]) for k in BOX)


def track_frames(run, frames, meta, detector, tracker, cfg, args, device):
    """Batch YOLO on accepted frames, update DeepSORT once per original frame.
    Empty updates on rejected frames preserve max_age in original frame units.
    """
    directory = run/"tracking"
    directory.mkdir()
    det_images=directory/"detection_frames"
    det_images.mkdir()
    observed = []
    fast=getattr(args,"fast_runtime",False)
    crop_metrics={}
    v4=getattr(args,"stable_v4",False)
    strict=getattr(args,"strict_v4_filter",False)
    scene_reid=getattr(args,"scene_reid",False)
    closeup_filter=getattr(args,"closeup_filter",False)
    legacy_brown_filter=getattr(args,"legacy_brown_filter",False)
    if strict:
        from scripts.pipeline.foreground_filter import box_evidence,reject_detection,summarize_tracks,can_recover,COLOR_FIELDS,foreground_anchor,reject_distant
        evidence_by_track={}
        candidate_audit=[]
        accepted_rows=[]
        anchors={}
        high_hits=defaultdict(int)
        tentative=defaultdict(list)
        confirmed_ids=set()
    if v4:
        from scripts.pipeline.stable_tracking import CameraMotion,deduplicate,filter_tracks,iou as box_iou
        from web_backend.target_scope import region_at,inside_scope
        motion=CameraMotion()
        confidence_by_track={}
        rejection=[]
    seen = set()
    detection_rows = []
    w,h = meta["width"],meta["height"]
    for start in range(0,len(frames),args.detect_batch):
        block = frames[start:start+args.detect_batch]
        images = [imread(run/r["image_path"]) for r in block]
        good = [i for i,r in enumerate(block) if r["accepted"]]
        def infer(batch):
            results=detector.predict(source=batch,
                    imgsz=int(cfg["imgsz"]), conf=min(float(cfg["conf"]),.20) if strict else float(cfg["conf"]), iou=float(cfg["iou"]),
                    device=device, half=getattr(args,'det_precision','fp32')=='fp16', rect=False, verbose=False)
            if fast:
                # One transfer per frame, not per scalar/box; release GPU results
                # before updating the sequential tracker.
                return [r.boxes.data.detach().cpu().numpy() for r in results]
            return results
        if fast:
            from scripts.pipeline.fast_runtime import batch_predict,clear_cuda_cache
            predictions=batch_predict(infer,[images[i] for i in good],clear_cuda_cache if device==0 else None) if good else []
        else:
            predictions=infer([images[i] for i in good]) if good else []
        if len(predictions) != len(good):
            raise RuntimeError("Detection batch size mismatch")
        by_index = dict(zip(good,predictions))
        for i,(r,img) in enumerate(zip(block,images)):
            detections = []
            candidates=[]
            det_view=img.copy()
            if v4:
                motion.add(r["frame"],img)
                region=region_at(args.scope,(int(r["frame"])-1)/max(1,len(frames)-1))
                if getattr(args,"scope_mode","manual_keyframes")=="manual_keyframes":
                    rx,ry,rw,rh=region
                    cv2.rectangle(det_view,(int(rx*w),int(ry*h)),(int((rx+rw)*w),int((ry+rh)*h)),(255,180,0),2)
            if i in by_index:
                proposals=((b[:4],float(b[-2]),int(b[-1])) for b in by_index[i]) if fast else (
                    (b.xyxy[0].cpu().numpy().tolist(),float(b.conf.item()),int(b.cls.item())) for b in by_index[i].boxes)
                for coords,conf,cls in proposals:
                    if cls != int(cfg["class_id"]):
                        continue
                    rect = clip_box(coords,w,h)
                    if rect is None:
                        continue
                    a,b,c,d = rect
                    candidates.append((rect,conf))
                    detection_rows.append(dict(frame=r["frame"],confidence=conf,**dict(zip(BOX,rect))))
                    x1,y1,x2,y2=map(int,rect)
                    cv2.rectangle(det_view,(x1,y1),(min(w-1,x2),min(h-1,y2)),(0,200,255),2)
                    cv2.putText(det_view,f"coconut_object {conf:.2f}",(x1,max(16,y1-6)),
                                cv2.FONT_HERSHEY_SIMPLEX,.5,(0,200,255),2)
            if v4:
                eligible=[]
                evidence_frame={}
                reasons={}
                anchor=0.
                if strict:
                    evidence_frame={rect:box_evidence(img,rect,int(cfg["imgsz"])) for rect,conf in candidates}
                    if closeup_filter:
                        anchor=foreground_anchor([(evidence_frame[rect],conf) for rect,conf in candidates if inside_scope(rect,region,w,h)],float(cfg["conf"]),legacy_brown_filter=legacy_brown_filter)
                for rect,conf in candidates:
                    a,b,c,d=rect
                    reason="OUTSIDE_TARGET" if not inside_scope(rect,region,w,h) else "TINY_BOX" if min(c-a,d-b)<8 else ""
                    if strict:
                        e=evidence_frame[rect]
                        e["foreground_anchor_edge"]=anchor
                        if not reason:reason=reject_detection(e,graphics=scene_reid,legacy_brown_filter=legacy_brown_filter)
                        if not reason and closeup_filter:reason=reject_distant(e,anchor)
                        if not reason and conf<float(cfg["conf"]) and not can_recover(rect,int(r["frame"]),anchors,motion.records):
                            reason="LOW_CONF_NO_TRACK_SUPPORT"
                        if reason:reasons[(rect,conf)]=reason
                    if reason:rejection.append(dict(frame=r["frame"],confidence=conf,reason=reason,**dict(zip(BOX,rect))))
                    else:eligible.append((rect,conf))
                accepted=deduplicate(eligible)
                for rect,conf in eligible:
                    if (rect,conf) not in accepted:
                        rejection.append(dict(frame=r["frame"],confidence=conf,reason="DUPLICATE_BOX",**dict(zip(BOX,rect))))
                        if strict:reasons[(rect,conf)]="DUPLICATE_BOX"
                if strict:
                    for rect,conf in candidates:
                        reason=reasons.get((rect,conf),"RECOVERED_LOW_CONF" if conf<float(cfg["conf"]) else "ACCEPTED")
                        entry=dict(frame=r["frame"],confidence=conf,decision=reason,**dict(zip(BOX,rect)),**evidence_frame[rect])
                        candidate_audit.append(entry)
                        if (rect,conf) in accepted:accepted_rows.append(entry)
                        else:
                            a,b,c,d=map(int,rect)
                            cv2.rectangle(det_view,(a,b),(min(w-1,c),min(h-1,d)),(30,30,220),2)
                            cv2.putText(det_view,reason,(a,max(16,b-20)),cv2.FONT_HERSHEY_SIMPLEX,.42,(30,30,220),1)
            else:
                accepted=candidates
            for (a,b,c,d),conf in accepted:
                detections.append(([a,b,c-a,d-b],conf,"coconut"))
            state=(f"raw={len(candidates)} | accepted={len(detections)}" if v4 else f"detections={len(detections)}") if r["accepted"] else "FILTERED: "+r.get("reason","quality/stride")
            cv2.putText(det_view,f"Frame {r['frame']} | {state}",(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
            imwrite(det_images/f"frame_{r['frame']:08d}.jpg",det_view,95)
            active_tracks=tracker.update(detections,img,camera_transform=motion.last_affine,include_tentative=True) if strict else tracker.update(detections,img,camera_transform=motion.last_affine) if v4 else tracker.update(detections,img)
            for track in active_tracks:
                # Do not count or crop Kalman-only predictions or rejected frames.
                if not r["accepted"] or track["predicted"] or track["missed_frames"] != 0:
                    continue
                rect=clip_box(track["bbox"],w,h)
                if rect is None:
                    continue
                tid=int(track["track_id"])
                key=(r["frame"],tid)
                if key in seen:
                    raise RuntimeError(f"Duplicate tracking observation: {key}")
                seen.add(key)
                if v4:
                    if not inside_scope(rect,region,w,h):continue
                    matches=[(box_iou(rect,bx),cf) for bx,cf in accepted]
                    best=max(matches,default=(0.,0.))
                    confidence_by_track[key]=best[1] if best[0]>=.3 else 0.
                    if strict:
                        if best[0]<.30:continue
                        evidence_by_track[key]=(evidence_frame[rect] if fast and rect in evidence_frame else box_evidence(img,rect,int(cfg["imgsz"])))
                        if best[1]>=float(cfg["conf"]):high_hits[tid]+=1
                        anchors[tid]=(int(r["frame"]),rect,high_hits[tid])
                observation=dict(frame=r["frame"],time_seconds=r["time_seconds"],track_id=tid,
                              **dict(zip(BOX,rect)),missed_frames=0,predicted=False)
                if fast:crop_metrics[key]=crop_score(img,rect)
                if strict:
                    if track.get("confirmed",False):
                        if tid not in confirmed_ids:
                            observed.extend(tentative.pop(tid,[]))
                            confirmed_ids.add(tid)
                        observed.append(observation)
                    else:
                        tentative[tid].append(observation)
                else:
                    observed.append(observation)
            if strict:
                # Expire old recovery anchors and unconfirmed buffers.
                anchors={tid:v for tid,v in anchors.items() if int(r["frame"])-v[0]<=3}
                for tid,buf in list(tentative.items()):
                    if int(r["frame"])-int(buf[-1]["frame"])>3:tentative.pop(tid,None)
        if (start//args.detect_batch)%20 == 0:
            print(f"Tracked {min(start+len(block),len(frames))}/{len(frames)} frames",flush=True)
    write_csv(directory/"detections.csv",["frame","confidence",*BOX],detection_rows)
    if v4:
        write_csv(directory/"tracks_raw.csv",TRACK,observed)
        observed,audit=filter_tracks(observed,confidence_by_track)
        if strict:
            color_audit=summarize_tracks(observed,evidence_by_track,legacy_brown_filter=legacy_brown_filter)
            for tid,entry in color_audit.items():
                entry["high_confidence_hits"]=high_hits[tid]
                if high_hits[tid]<3 and entry["decision"]=="KEEP":entry["decision"]="REJECT_INSUFFICIENT_STRONG_HITS"
            observed=[r for r in observed if color_audit[int(r["track_id"])]["decision"]=="KEEP"]
            write_csv(directory/"foreground_track_filter.csv",["track_id","observations","high_confidence_hits","median_brown","median_green","brown_vote_fraction","ground_like_fraction","decision"],list(color_audit.values()))
            fields=["frame","confidence","decision",*BOX,*COLOR_FIELDS]
            write_csv(directory/"foreground_detection_audit.csv",fields,candidate_audit)
            write_csv(directory/"accepted_detections.csv",fields,accepted_rows)
        write_csv(directory/"track_filter.csv",["track_id","observations","mean_detection_confidence","decision"],audit)
        write_csv(directory/"rejected_detections.csv",["frame","confidence","reason",*BOX],rejection)
        write_json(directory/"camera_motion.json",motion.records)
    write_csv(directory/"tracks.csv",TRACK,observed)
    if fast:args._crop_metrics={ (int(r["frame"]),int(r["track_id"])):crop_metrics[(int(r["frame"]),int(r["track_id"]))] for r in observed }
    return observed


def smooth_tracks(rows, max_gap=2, min_iou=.3, strength=.35):
    """Centered, local-track-only smoothing for visualization, not identity evidence.
    Interpolate bounded gaps only between overlapping confirmed endpoints.
    """
    grouped=defaultdict(list)
    for r in rows:
        grouped[int(r["track_id"])].append(r)
    rendered=[]
    for tid,seq in grouped.items():
        seq=sorted(seq,key=lambda r:int(r["frame"]))
        smooth=[]
        for i,r in enumerate(seq):
            base=np.array(box_of(r))
            neighbors=[]
            for j in (i-1,i+1):
                if 0<=j<len(seq):
                    q=seq[j]
                    if abs(int(q["frame"])-int(r["frame"]))==1 and iou(base,box_of(q))>=min_iou:
                        neighbors.append(box_of(q))
            coords=(1-strength)*base+strength*np.mean(neighbors,axis=0) if neighbors else base
            smooth.append(dict(r,**dict(zip(BOX,map(float,coords))),overlay_type="OBSERVED"))
        for i,r in enumerate(smooth):
            rendered.append(r)
            if i+1==len(smooth):
                continue
            q=smooth[i+1]
            gap=int(q["frame"])-int(r["frame"])-1
            if 0<gap<=max_gap and iou(box_of(r),box_of(q))>=min_iou:
                for j in range(1,gap+1):
                    alpha=j/(gap+1)
                    xy=(1-alpha)*np.array(box_of(r))+alpha*np.array(box_of(q))
                    rendered.append(dict(r,frame=int(r["frame"])+j,
                        time_seconds=(1-alpha)*float(r["time_seconds"])+alpha*float(q["time_seconds"]),
                        **dict(zip(BOX,map(float,xy))),predicted=True,missed_frames=j,
                        overlay_type="INTERPOLATED"))
    return sorted(rendered,key=lambda r:(int(r["frame"]),int(r["track_id"])))


def crop_score(img, rect):
    h,w=img.shape[:2]
    a,b,c,d=rect
    roi=img[int(b):math.ceil(d),int(a):math.ceil(c)]
    if roi.size==0:
        return None
    blur,mean,clipped=quality_metrics(roi,max_side=160)
    edge=int(a<=1 or b<=1 or c>=w-1 or d>=h-1)
    # Bounded heuristic: detail, visible area, exposure and boundary clipping.
    score=(.55*min(1.,math.log1p(blur)/math.log1p(500)) +
           .25*min(1.,math.sqrt((c-a)*(d-b))/160) +
           .20*max(0.,1.-abs(mean-128)/128))*(1.-.5*clipped)*(.65 if edge else 1.)
    return score,blur,edge


def select_crops(run,frames,rows,args):
    from scripts.pipeline.extract_track_crops_fast import square_crop_b9
    out=run/"crops"
    out.mkdir()
    byframe=defaultdict(list)
    for r in rows:
        byframe[int(r["frame"])].append(r)
    grouped=defaultdict(list)
    lookup={r["frame"]:r for r in frames}
    cached=getattr(args,"_crop_metrics",{}) if getattr(args,"fast_runtime",False) else {}
    for fr,rs in sorted(byframe.items()):
        img=None
        for r in rs:
            key=(fr,int(r["track_id"]))
            if key in cached:
                metrics=cached[key]
            else:
                if img is None:img=imread(run/lookup[fr]["image_path"])
                metrics=crop_score(img,box_of(r))
            if metrics is not None:
                score,blur,edge=metrics
                grouped[int(r["track_id"])].append(dict(r,quality_score=score,
                                      crop_blur=blur,boundary_clipped=edge))
    selected=[]
    candidates=[]
    for tid,rs in sorted(grouped.items()):
        rs=sorted(rs,key=lambda r:int(r["frame"]))
        n=min(len(rs),args.max_crops_per_track)
        chosen=set()
        for j in range(n):
            seg=rs[j*len(rs)//n:(j+1)*len(rs)//n]
            best=max(seg,key=lambda r:(r["quality_score"],-int(r["frame"])))
            selected.append(best)
            chosen.add(int(best["frame"]))
        candidates.extend(dict(r,selected=int(r["frame"]) in chosen) for r in rs)
    write_csv(out/"crop_quality.csv",[*TRACK,"quality_score","crop_blur","boundary_clipped","selected"],candidates)
    index=[]
    selected_byframe=defaultdict(list)
    for r in selected:
        selected_byframe[int(r["frame"])].append(r)
    for fr,rs in sorted(selected_byframe.items()):
        img=imread(run/lookup[fr]["image_path"])
        for r in rs:
            crop=square_crop_b9(img,box_of(r),args.crop_size)
            if crop is None:
                continue
            sub=out/f"ID_{int(r['track_id']):05d}"
            sub.mkdir(exist_ok=True)
            file=sub/f"frame_{fr:08d}.jpg"
            imwrite(file,crop,92)
            index.append(dict(r,crop_width=args.crop_size,crop_height=args.crop_size,
                              image_path=file.relative_to(out).as_posix()))
    write_csv(out/"crop_index.csv",INDEX,index)
    write_json(out/"crop_settings.json",dict(schema_version="frame_aligned_v2",
        sampling_version="offline_v3_quality_time_stratified",track_frame_base=1,
        source_video=str(args.video),tracking_csv=str(run/"tracking"/"tracks.csv"),
        crop_mode="square_b9",square_size=args.crop_size,max_crops_per_track=args.max_crops_per_track,
        source_confirmed_rows=len(rows),crops_saved=len(index)))
    return index


def classify(run,index,args,device):
    if not index:
        write_csv(run/"classification_predictions.csv",PRED,[])
        return
    from PIL import Image
    from src.coconut_cls.inference import CoconutClassifier
    classifier=CoconutClassifier(weights_path=str(path(args.cls_weights)),image_size=args.cls_size,
                                  device="cuda:0" if device==0 else "cpu", model_name=args.cls_model)
    rows=[]
    embedding_rows=[]
    for start in range(0,len(index),args.cls_batch):
        block=index[start:start+args.cls_batch]
        imgs=[]
        for r in block:
            with Image.open(run/"crops"/r["image_path"]) as image:
                imgs.append(image.convert("RGB"))
        if getattr(args,"fast_runtime",False):
            from scripts.pipeline.fast_runtime import batch_predict,clear_cuda_cache
            predictions=batch_predict(lambda batch:classifier.predict_batch(batch,include_embedding=getattr(args,"stable_v4",False)),imgs,clear_cuda_cache if device==0 else None)
        else:
            predictions=classifier.predict_batch(imgs,include_embedding=True) if getattr(args,"stable_v4",False) else classifier.predict_batch(imgs)
        if len(predictions)!=len(block):
            raise RuntimeError("Classification batch size mismatch")
        for r,p in zip(block,predictions):
            if getattr(args,"stable_v4",False):
                embedding_rows.append(dict(track_id=r["track_id"],frame=r["frame"],embedding=p["embedding"]))
            rows.append(dict(r,predicted_class=p["predicted_class"],confidence=p["confidence"],
                            **{f"prob_{c}":p["probabilities"][c] for c in CLASSES}))
    write_csv(run/"classification_predictions.csv",PRED,rows)
    if embedding_rows:write_json(run/"deep_embeddings.json",embedding_rows)


def module(name,*argv):
    subprocess.run([sys.executable,"-m",name,*map(str,argv)],cwd=ROOT,check=True)


def empty_result(out,run,frames,observed,args):
    out.mkdir()
    write_csv(out/"global_inventory.csv",INV,[])
    write_csv(out/"global_id_mapping.csv",MAP,[])
    tids=sorted({int(r["track_id"]) for r in observed})
    write_csv(out/"unclassified_local_tracks.csv",["track_id"],[{"track_id":t} for t in tids])
    status="NO_ACCEPTED_FRAMES" if not any(r["accepted"] for r in frames) else "NO_CLASSIFIED_OBSERVATIONS"
    row=dict(video_run=run.name,status=status,reid_similarity_threshold=args.min_similarity,
        local_track_ids_classified=0,global_ids_classified=0,auto_merges_executed=0,
        unclassified_local_track_ids=len(tids),mature_coconut_unique=0,young_coconut_unique=0,
        coconut_flower_structures_unique=0,uncertain_global_ids=0,visible_fruit_inventory=0,
        harvest_1_to_2_months_nominal_fruits=0,harvest_3_to_4_months_nominal_fruits=0,
        harvest_5_to_6_months_nominal_fruits="",
        method_note="No classified observations; zero output is not evidence of no fruit.")
    if args.min_global_frame_ratio>0:
        from scripts.pipeline.global_frame_coverage import FIELDS
        write_csv(out/"global_frame_coverage_audit.csv",FIELDS,[])
        row.update(global_ids_before_coverage_filter=0,global_ids_rejected_low_coverage=0,min_global_frame_ratio=args.min_global_frame_ratio)
    write_csv(out/"yield_summary.csv",list(row),[row])
    write_json(out/"yield_summary.json",row)


def render(run,frames,meta,overlay,out,stable=False):
    """Save each final annotated frame and rebuild MP4 at nominal original FPS.
    Interpolated boxes are visibly distinguished and never count as observations.
    """
    mapping={int(r["local_track_id"]):r["global_id"] for r in read_csv(out/"global_id_mapping.csv")}
    inventory={r["global_id"]:r for r in read_csv(out/"global_inventory.csv")}
    byframe=defaultdict(list)
    for r in overlay:
        byframe[int(r["frame"])].append(r)
    detection_counts=defaultdict(int)
    detection_file=run/"tracking"/"detections.csv"
    if detection_file.is_file():
        for det in read_csv(detection_file):
            detection_counts[int(det["frame"])]+=1
    accepted_file=run/"tracking"/"accepted_detections.csv"
    accepted_counts=defaultdict(int)
    if accepted_file.is_file():
        for det in read_csv(accepted_file):accepted_counts[int(det["frame"])]+=1
    images=out/"annotated_frames"
    images.mkdir()
    frame_rows=[]
    object_rows=[]
    w,h=meta["width"],meta["height"]
    ow,oh=w+w%2,h+h%2
    writer=cv2.VideoWriter(str(out/"result_global_reid.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),
                           meta["fps"],(ow,oh))
    if not writer.isOpened():
        raise RuntimeError("Cannot initialize MP4 writer")
    colors={"mature_coconut":(0,200,0),"young_coconut":(255,180,0),
            "coconut_flower":(200,80,220),"uncertain":(0,180,255)}
    try:
        for r in frames:
            fr=r["frame"]
            img=imread(run/r["image_path"])
            observed_ids={c:set() for c in CLASSES}
            unknown_ids=set()
            interpolated=0
            drawn=0
            for t in byframe[fr]:
                tid=int(t["track_id"])
                gid=mapping.get(tid,"")
                info=inventory.get(gid,{})
                status=info.get("status","UNCLASSIFIED")
                label_class=info.get("final_class","uncertain")
                confirmed=status.startswith("CONFIRMED") and label_class in CLASSES
                rect=clip_box(box_of(t),w-1,h-1)
                if rect is None:
                    continue
                a,b,c,d=map(int,rect)
                interp=t["overlay_type"]=="INTERPOLATED"
                color=(0,180,255) if (interp and not stable) or not confirmed else colors[label_class]
                if stable and interp:
                    for x in range(a,c,12):
                        cv2.line(img,(x,b),(min(c,x+6),b),color,2)
                        cv2.line(img,(x,d),(min(c,x+6),d),color,2)
                    for y in range(b,d,12):
                        cv2.line(img,(a,y),(a,min(d,y+6)),color,2)
                        cv2.line(img,(c,y),(c,min(d,y+6)),color,2)
                else:cv2.rectangle(img,(a,b),(c,d),color,2)
                identity=gid if gid else f"L{tid}"
                label=f"{identity} {label_class if confirmed else 'uncertain'}"+(" [ctx]" if status=="CONFIRMED_CONTEXT" else "")+(" [interp]" if interp else "")
                cv2.putText(img,label,(a,max(16,b-6)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2)
                drawn+=1
                if interp:
                    interpolated+=1
                elif confirmed:
                    observed_ids[label_class].add(gid)
                else:
                    unknown_ids.add(identity)
                object_rows.append(dict(frame=fr,time_seconds=r["time_seconds"],local_track_id=tid,
                    global_id=gid,final_class=label_class if confirmed else "uncertain",
                    class_confidence=info.get("class_confidence",""),status=status,
                    overlay_type=t["overlay_type"],x1=a,y1=b,x2=c,y2=d))
            caption=f"Offline | frame {fr} | boxes {drawn}"+(" | filtered" if not r["accepted"] else "")
            cv2.putText(img,caption,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
            imgfile=images/f"frame_{fr:08d}.jpg"
            imwrite(imgfile,img,95)
            frame_rows.append(dict(frame=fr,time_seconds=r["time_seconds"],accepted=r["accepted"],
                filter_reason=r.get("reason",""),raw_image=r["image_path"],
                detection_image=f"tracking/detection_frames/frame_{fr:08d}.jpg" if detection_file.is_file() else "",
                annotated_image=imgfile.relative_to(run).as_posix(),raw_detections=detection_counts[fr],
                accepted_detections=accepted_counts[fr] if accepted_file.is_file() else "",
                mature_observed=len(observed_ids["mature_coconut"]),young_observed=len(observed_ids["young_coconut"]),
                flower_observed=len(observed_ids["coconut_flower"]),uncertain_observed=len(unknown_ids),
                interpolated_boxes=interpolated,drawn_boxes=drawn))
            if (ow,oh)!=(w,h):
                img=cv2.copyMakeBorder(img,0,oh-h,0,ow-w,cv2.BORDER_CONSTANT,value=(0,0,0))
            writer.write(img)
    finally:
        writer.release()
    result=out/"result_global_reid.mp4"
    if not result.is_file() or result.stat().st_size==0:
        raise RuntimeError("Rendered video missing")
    cap=cv2.VideoCapture(str(result))
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(frames):
            raise RuntimeError("Rendered video frame count mismatch")
    finally:
        cap.release()
    write_csv(out/"frame_results.csv",list(frame_rows[0]),frame_rows)
    write_csv(out/"frame_objects.csv",["frame","time_seconds","local_track_id","global_id","final_class",
        "class_confidence","status","overlay_type",*BOX],object_rows)
    from scripts.pipeline.fast_runtime import flush_images
    flush_images()
    if len(list(images.glob("frame_*.jpg")))!=len(frames):
        raise RuntimeError("Annotated image count mismatch")
    if detection_file.is_file() and len(list((run/"tracking"/"detection_frames").glob("frame_*.jpg")))!=len(frames):
        raise RuntimeError("Detection image count mismatch")



def report(out,meta,times,observed,overlay,index):
    row=read_csv(out/"yield_summary.csv")[0]
    stats=dict(**meta,confirmed_observations=len(observed),
        local_track_ids_observed=len({r["track_id"] for r in observed}),
        selected_crops=len(index),annotated_frames=len(list((out/"annotated_frames").glob("frame_*.jpg"))),
        interpolated_overlay_boxes=sum(r["overlay_type"]=="INTERPOLATED" for r in overlay),
        stage_seconds=times,model_validation="Not evaluated against physical-object ground truth")
    audit_path=out.parent/"tracking"/"foreground_detection_audit.csv"
    if audit_path.is_file():
        from collections import Counter
        stats["foreground_detection_decisions"]=dict(Counter(r["decision"] for r in read_csv(audit_path)))
        stats["foreground_track_decisions"]=dict(Counter(r["decision"] for r in read_csv(out.parent/"tracking"/"foreground_track_filter.csv")))
    write_json(out/"v3_processing_summary.json",stats)
    items=[("Mature","mature_coconut_unique"),("Young","young_coconut_unique"),
           ("Flower structures","coconut_flower_structures_unique"),("Uncertain IDs","uncertain_global_ids")]
    cards="".join(f"<li>{label}: <b>{html.escape(row.get(key,'0'))}</b></li>" for label,key in items)
    links=" ".join(f'<a href="{f}">{f}</a>' for f in ["result_global_reid.mp4","yield_summary.csv",
          "yield_summary.json","global_inventory.csv","global_id_mapping.csv","v3_processing_summary.json",
          "frame_results.csv","frame_objects.csv","bunch_context_audit.csv","bunch_context_pairs.csv",
          "global_inventory_before_context.csv","yield_summary_before_context.csv","global_frame_coverage_audit.csv","global_id_images/ALL_GLOBAL_IDS.html"]
          if (out/f).is_file())
    (out/"KET_QUA_CUOI_CUNG.html").write_text(
        f"<!doctype html><html><meta charset='utf-8'><title>Coconut V3</title>"
        f"<body style='font:16px Arial;max-width:900px;margin:40px auto'><h1>Coconut V3</h1>"
        f"<p>Status: {html.escape(row['status'])}</p><ul>{cards}</ul>"
        f"<p>Frames accepted: {meta['accepted_frames']}/{meta['decoded_frames']}; selected crops: {len(index)}.</p>"
        f"<p>Nominal harvest: mature 1–2 months; young 3–4 months (planning assumptions only). Flowers excluded.</p>"
        f"<p>{html.escape(row.get('method_note',''))}</p>"
        f"<p>Counts are visible-object estimates, not validated biological forecasts. Interpolated boxes are visualization only.</p>"
        f"<p>{links}</p><p><a href='annotated_frames/'>Annotated frames</a> | "
        f"<a href='../tracking/detection_frames/'>Detection frames</a> | <a href='../frames/'>Raw frames</a></p></body></html>",encoding="utf-8")


def arguments(argv=None):
    p=argparse.ArgumentParser(description="Coconut V3 offline frame-based pipeline")
    p.add_argument("--video",required=True)
    p.add_argument("--stable-v4",action="store_true")
    p.add_argument("--relaxed-reid",action="store_true")
    p.add_argument("--balanced-v4",action="store_true")
    p.add_argument("--scene-consensus",action="store_true")
    p.add_argument("--force-bunch-majority",action="store_true")
    p.add_argument("--repair-duplicate-overlap",action="store_true")
    p.add_argument("--repair-sparse-overlap",action="store_true")
    p.add_argument("--repair-bracketed-overlap",action="store_true")
    p.add_argument("--min-global-frame-ratio",type=float,default=0.)
    p.add_argument("--maturity-evidence",action="store_true")
    p.add_argument("--temporal-maturity",action="store_true")
    p.add_argument("--independent-size",action="store_true")
    p.add_argument("--exclude-nearby-size-refs",action="store_true")
    p.add_argument("--bunch-first-size",action="store_true")
    p.add_argument("--fast-runtime",action="store_true",help="Bounded asynchronous JPEG writes, cached crop metrics and CUDA batch backoff")
    p.add_argument("--strict-v4-filter",action="store_true")
    p.add_argument("--legacy-brown-filter",action="store_true",help="Historical profiles only: reject brown detections/tracks and brown young-color conflicts")
    p.add_argument("--scene-reid",action="store_true")
    p.add_argument("--closeup-filter",action="store_true")
    p.add_argument("--target-scope",help="Job snapshot JSON with target_scope keyframes")
    p.add_argument("--run-name",required=True)
    p.add_argument("--config",default="configs/tracking/deepsort.yaml")
    p.add_argument("--det-weights",default=None)
    p.add_argument("--cls-weights",default="models/classification/resnet101best.pth")
    p.add_argument("--cls-model",choices=["resnet101","mobilenet_v2"],default="resnet101")
    p.add_argument("--det-precision",choices=["fp32","fp16"],default="fp32",help="YOLO inference only; FP16 requires CUDA")
    p.add_argument("--det-size",type=int,default=768)
    p.add_argument("--cls-size",type=int,default=224)
    p.add_argument("--bunch-context",action="store_true",help="Experimental conservative fruit-neighborhood voting after Global Re-ID")
    p.add_argument("--context-weight",type=float,default=.45)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--max-frames",type=int,default=0)
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--detect-batch",type=int,default=4)
    p.add_argument("--cls-batch",type=int,default=2)
    p.add_argument("--min-blur",type=float,default=20.)
    p.add_argument("--min-mean",type=float,default=30.)
    p.add_argument("--max-mean",type=float,default=225.)
    p.add_argument("--max-clipped",type=float,default=.65)
    p.add_argument("--no-quality-filter",action="store_true")
    p.add_argument("--jpeg-quality",type=int,default=95)
    p.add_argument("--max-crops-per-track",type=int,default=8)
    p.add_argument("--crop-size",type=int,default=1080)
    p.add_argument("--min-similarity",type=float,default=.90)
    p.add_argument("--deep-similarity",type=float,default=.82)
    p.add_argument("--min-crops",type=int,default=3)
    p.add_argument("--class-threshold",type=float,default=.60)
    p.add_argument("--smooth-strength",type=float,default=.35)
    p.add_argument("--smooth-iou",type=float,default=.30)
    p.add_argument("--interpolate-gap",type=int,default=2)
    a=p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",a.run_name):
        p.error("run-name must contain only letters, digits, underscore or hyphen")
    if min(a.stride,a.detect_batch,a.cls_batch,a.max_crops_per_track,a.min_crops)<1 or min(a.crop_size,a.cls_size,a.det_size)<64 or a.det_size%32!=0:
        p.error("Invalid batch, stride, crop count or image size")
    if a.max_frames<0 or a.interpolate_gap<0 or not 1<=a.jpeg_quality<=100:
        p.error("Invalid max-frames, interpolation gap or JPEG quality")
    if not all(math.isfinite(x) and 0<=x<=1 for x in (a.max_clipped,a.min_similarity,a.deep_similarity,a.class_threshold,a.smooth_strength,a.smooth_iou)):
        p.error("Ratios must be finite in [0,1]")
    if not math.isfinite(a.context_weight) or not 0<=a.context_weight<=.5:
        p.error("Context weight must be in [0,0.5]")
    if not (math.isfinite(a.min_blur) and a.min_blur>=0 and 0<=a.min_mean<=a.max_mean<=255):
        p.error("Invalid quality thresholds")
    return a


def main(argv=None):
    args=arguments(argv)
    if args.legacy_brown_filter and not args.strict_v4_filter:raise ValueError("Legacy brown filtering requires foreground filtering")
    if args.closeup_filter and not args.strict_v4_filter:raise ValueError("Close-up filtering requires foreground filtering")
    if args.scene_reid and not args.strict_v4_filter:raise ValueError("Scene Re-ID requires foreground filtering")
    if args.strict_v4_filter and not args.stable_v4:raise ValueError("Foreground filtering requires V4")
    if args.stable_v4:
        from web_backend.target_scope import validate_scope,full_frame_scope
        if args.target_scope:
            scope_snapshot=json.loads(path(args.target_scope).read_text(encoding="utf-8"))
            args.scope=validate_scope(scope_snapshot["target_scope"])
            args.scope_mode=scope_snapshot.get("target_scope_mode","manual_keyframes")
        else:
            args.scope=full_frame_scope()
            args.scope_mode="automatic_full_frame"
        if args.scope_mode not in ("manual_keyframes","automatic_full_frame") or (args.scope_mode=="automatic_full_frame" and args.scope!=full_frame_scope()):raise ValueError("Invalid target scope mode")
    import torch
    import yaml
    from ultralytics import YOLO
    from src.coconut_tracking.deepsort_tracker import CoconutTracker
    video=path(args.video)
    if not video.is_file() or video.suffix.lower()!=".mp4":
        raise FileNotFoundError(f"Original MP4 required: {video}")
    cfg=yaml.safe_load(path(args.config).read_text(encoding="utf-8"))
    cfg["detector"]["imgsz"]=args.det_size
    weights=path(args.det_weights or cfg["detector"]["weights"])
    for f in (weights,path(args.cls_weights)):
        if not f.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {f}")
    use_gpu=args.device!="cpu" and torch.cuda.is_available()
    if args.device=="cuda" and not use_gpu:
        raise RuntimeError("CUDA requested but unavailable")
    if args.det_precision=="fp16" and not use_gpu:
        raise RuntimeError("FP16 detector experiment requires CUDA; no silent CPU fallback")
    device=0 if use_gpu else "cpu"
    run=ROOT/"outputs"/"pipeline_v3"/args.run_name
    run.mkdir(parents=True,exist_ok=False)
    times={}
    started=time.perf_counter()
    def stage(name,fn):
        print(f"=== {name} ===",flush=True)
        t=time.perf_counter()
        from scripts.pipeline.fast_runtime import image_writes
        with image_writes(args.fast_runtime and name in ("frame_extraction","detection_tracking","crop_selection","render_video")):
            result=fn()
        times[name]=round(time.perf_counter()-t,3)
        write_json(run/"stage_times.json",times)
        return result
    try:
        write_json(run/"pipeline_settings.json",dict(**vars(args),resolved_video=str(video),
                    detector_config=cfg["detector"],tracker_config=cfg["deepsort"],
                    detector_weights=str(weights),classifier_weights=str(path(args.cls_weights)),
                    resolved_device="cuda:0" if use_gpu else "cpu",pipeline_version="V4_offline" if args.stable_v4 else "V3_offline"))
        frames,meta=stage("frame_extraction",lambda:extract_frames(video,run,args))
        def detection_tracking():
            detector=YOLO(str(weights))
            if int(cfg["detector"]["class_id"]) not in detector.names:
                raise ValueError("Configured detection class not present")
            tracker=CoconutTracker(config=cfg["deepsort"],use_gpu=use_gpu)
            return track_frames(run,frames,meta,detector,tracker,cfg["detector"],args,device)
        print(f"Detection input: {args.det_size}x{args.det_size} | Classification input: {args.cls_size}x{args.cls_size}",flush=True)
        observed=stage("detection_tracking",detection_tracking)
        if args.stable_v4:
            from scripts.pipeline.stable_tracking import stable_overlay
            motion={int(k):v for k,v in json.loads((run/"tracking"/"camera_motion.json").read_text()).items()}
            overlay=stage("bbox_smoothing",lambda:stable_overlay(observed,motion,args.interpolate_gap,args.smooth_strength,preserve_observed=args.balanced_v4))
        else:
            overlay=stage("bbox_smoothing",lambda:smooth_tracks(observed,args.interpolate_gap,args.smooth_iou,args.smooth_strength))
        write_csv(run/"tracking"/"overlay_tracks.csv",[*TRACK,"overlay_type"],overlay)
        index=stage("crop_selection",lambda:select_crops(run,frames,observed,args))
        stage("classification",lambda:classify(run,index,args,device))
        final=run/"final_results"
        if index:
            stage("local_voting",lambda:module("scripts.pipeline.vote_track_classes","--input",
                run/"classification_predictions.csv","--output",run/"track_classification.csv",
                "--min-crops",args.min_crops))
            stage("global_reid",lambda:module("scripts.pipeline.auto_reid_yield","--run",run,"--output",final,
                "--min-similarity",args.min_similarity,"--deep-similarity",args.deep_similarity,"--min-crops",args.min_crops,
                "--class-threshold",args.class_threshold,"--cls-model",args.cls_model,"--max-embed-crops",min(12,args.max_crops_per_track),*(["--stable-v4"] if args.stable_v4 else []),*(["--strict-v4-filter"] if args.strict_v4_filter else []),*(["--legacy-brown-filter"] if args.legacy_brown_filter else []),*(["--relaxed-reid"] if args.relaxed_reid else []),*(["--balanced-v4"] if args.balanced_v4 else []),*(["--scene-consensus"] if args.scene_consensus else []),*(["--repair-duplicate-overlap"] if args.repair_duplicate_overlap else []),*(["--repair-sparse-overlap"] if args.repair_sparse_overlap else []),*(["--repair-bracketed-overlap"] if args.repair_bracketed_overlap else []),"--min-global-frame-ratio",args.min_global_frame_ratio,*(["--maturity-evidence"] if args.maturity_evidence else []),*(["--scene-reid"] if args.scene_reid else [])))
        else:
            empty_result(final,run,frames,observed,args)
        if args.stable_v4:
            identity={int(r["local_track_id"]):r["global_id"] for r in read_csv(final/"global_id_mapping.csv")}
            if args.repair_duplicate_overlap:
                from scripts.pipeline.duplicate_tracklets import unique_global_observations
                observed,duplicate_audit=unique_global_observations(observed,identity)
                write_csv(final/"duplicate_observation_audit.csv",["frame","global_id","kept_local_id","suppressed_local_id"],duplicate_audit)
            overlay=stable_overlay([r for r in observed if int(r["track_id"]) in identity],motion,args.interpolate_gap,args.smooth_strength,identity,preserve_observed=args.balanced_v4)
            if args.balanced_v4:
                from scripts.pipeline.stable_tracking import recover_overlay_detections
                accepted_file=run/"tracking"/"accepted_detections.csv"
                if accepted_file.is_file():
                    overlay=recover_overlay_detections(overlay,read_csv(accepted_file),motion,observed,identity,args.interpolate_gap)
            from web_backend.target_scope import inside_scope,region_at
            overlay=[r for r in overlay if inside_scope(box_of(r),region_at(args.scope,(int(r["frame"])-1)/max(1,len(frames)-1)),meta["width"],meta["height"])]
            write_csv(run/"tracking"/"overlay_final.csv",[*TRACK,"overlay_type"],overlay)
        if args.bunch_context or args.balanced_v4:
            from scripts.pipeline.bunch_context import apply_context
            stage("bunch_context",lambda:apply_context(final,observed,args.class_threshold,args.min_crops,args.context_weight,adaptive=args.balanced_v4,consensus=args.scene_consensus,force_majority=args.force_bunch_majority,stable_broad=args.repair_duplicate_overlap,maturity_run=run if args.maturity_evidence else None,temporal_maturity=args.temporal_maturity,independent_size=args.independent_size,exclude_nearby_size_refs=args.exclude_nearby_size_refs,bunch_first_size=args.bunch_first_size))
        from scripts.pipeline.export_global_id_images import export_global_images
        stage("global_id_images",lambda:export_global_images(run))
        stage("render_video",lambda:render(run,frames,meta,overlay,final,stable=args.stable_v4))
        times["total"]=round(time.perf_counter()-started,3)
        report(final,meta,times,observed,overlay,index)
        write_json(run/"run_status.json",{"status":"COMPLETED","stage_seconds":times})
        print(f"V3 complete: {final}",flush=True)
        return final
    except Exception as exc:
        write_json(run/"run_status.json",{"status":"FAILED","error":str(exc),"stage_seconds":times})
        raise


if __name__=="__main__":
    main()
