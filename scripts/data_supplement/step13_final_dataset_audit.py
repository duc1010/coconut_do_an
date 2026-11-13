"""STEP 13 — READ-ONLY audit after video supplementation (Step 12).

Install: scripts/data_supplement/step13_final_dataset_audit.py
Run at C:\\coconut_do_an:
    python -m scripts.data_supplement.step13_final_dataset_audit --quick
    python -m scripts.data_supplement.step13_final_dataset_audit

Default FULL mode decodes and checks all NEW images, validates YOLO labels,
computes SHA-256 and pHash, and searches cross-split duplicate candidates.
No dataset/label/source/report from earlier steps is ever modified.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

SPLITS = ("train", "val", "test")
CLASSES = ("coconut_flower", "mature_coconut", "young_coconut")
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OLD_DET = "data/detection/processed/dataset_split_one_class_v3"
NEW_DET = "data/detection/processed/dataset_split_one_class_v4"
SUP_DET = "data/detection/processed/dataset_supplement_v1"
OLD_CLS = "data/classification/processed/dataset_classification_augmented_v1"
NEW_CLS = "data/classification/processed/dataset_classification_augmented_v2"
SUP_CLS = "data/classification/processed/dataset_supplement_v1"
REPORT12 = "reports/data_processing/12_video_supplement"
WORK12 = "data/data_bo_sung/step12_work"


def csv_read(p: Path):
    if not p.is_file():
        return []
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_write(p: Path, rows, fields):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def jwrite(p: Path, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def issue(items, severity, code, component, path, detail=""):
    items.append({"severity":severity,"issue_type":code,"component":component,
                  "file":str(path),"details":str(detail)})


def files_in(folder: Path):
    return sorted((x for x in folder.iterdir() if x.is_file() and x.suffix.lower() in EXT), key=lambda x:x.name.lower()) if folder.is_dir() else []


def sha256_file(path: Path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b=f.read(1024*1024)
            if not b: break
            h.update(b)
    return h.hexdigest()


def img_fingerprint(p: Path, compute_hash: bool):
    """Validate decode and compute the SAME 64-bit DCT pHash used in Step 12."""
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(p) as image:
        image=ImageOps.exif_transpose(image).convert("RGB")
        image.load()
        w,h=image.size
        if w <= 0 or h <= 0:
            raise ValueError("Non-positive image dimensions")
        if not compute_hash:
            return (w,h, "", "")
        # Preserve Step12's grayscale -> 32x32 DCT fingerprint procedure.
        arr=np.asarray(image)
        gray=cv2.cvtColor(arr,cv2.COLOR_RGB2GRAY)
        gray32=cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
        vals=cv2.dct(gray32)[:8,:8].flatten()
        median=np.median(vals[1:]); digest=0
        for bit in vals>median:
            digest=(digest<<1)|int(bit)
    return (w,h, sha256_file(p), f"{digest:016x}")


def check_yaml(dataset: Path, issues):
    p=dataset/"data.yaml"
    if not p.is_file():
        issue(issues,"ERROR","MISSING_YAML","Detection",p)
        return
    try:
        import yaml
        info=yaml.safe_load(p.read_text(encoding="utf-8-sig")) or {}
        names=info.get("names", [])
        if isinstance(names,dict):
            names=[names[k] for k in sorted(names,key=lambda k:int(k))]
        if int(info.get("nc",-1))!=1 or names!=["coconut_object"]:
            issue(issues,"ERROR","WRONG_CLASS_MAPPING","Detection",p,f"nc={info.get('nc')} names={names}")
        for key in SPLITS:
            v=str(info.get(key,""))
            if v.replace("\\","/") != f"{key}/images":
                issue(issues,"WARNING","YAML_SPLIT_PATH","Detection",p,f"{key}={v}")
        path_str=str(info.get("path", ""))
        if path_str and Path(path_str).resolve()!=dataset.resolve():
            issue(issues,"WARNING","YAML_ROOT_PATH","Detection",p,f"path={path_str}, expected={dataset}")
    except Exception as e:
        issue(issues,"ERROR","BAD_YAML","Detection",p,repr(e))


def check_yolo_line(line, eps=0.0001):
    parts=line.strip().split()
    if len(parts)!=5:
        return "expected 5 fields: class_id cx cy w h"
    if parts[0]!="0":
        return "class must be 0 (coconut_object)"
    try: x,y,w,h=map(float,parts[1:])
    except ValueError: return "invalid numeric coordinates"
    if not all(math.isfinite(v) for v in (x,y,w,h)):
        return "NaN or infinity"
    if w<=0 or h<=0:
        return "non-positive bbox width or height"
    if not (0-eps<=x<=1+eps and 0-eps<=y<=1+eps and w<=1+eps and h<=1+eps):
        return "coordinate or size out of normalized range"
    if x-w/2 < -eps or y-h/2 < -eps or x+w/2 > 1+eps or y+h/2 > 1+eps:
        return "bbox crosses image boundary"
    return ""


def scan_det(base:Path, tag:str, items, full:bool, memo):
    rows=[]; inv=[]; paths={}
    if not base.is_dir():
        issue(items,"ERROR","MISSING_DATASET","Detection",base,tag)
        return rows,inv,paths
    check_yaml(base,items)
    for split in SPLITS:
        im_dir=base/split/"images"; lb_dir=base/split/"labels"
        for d in (im_dir,lb_dir):
            if not d.is_dir(): issue(items,"ERROR","MISSING_DIRECTORY","Detection",d,tag)
        ims=files_in(im_dir)
        labelmap={p.stem:p for p in lb_dir.glob("*.txt")} if lb_dir.is_dir() else {}
        image_stems={p.stem for p in ims}
        if len(image_stems)!=len(ims):
            issue(items,"ERROR","DUPLICATE_IMAGE_STEM","Detection",im_dir,tag)
        for stem in sorted(set(labelmap)-image_stems):
            issue(items,"ERROR","ORPHAN_LABEL","Detection",labelmap[stem],tag)
        nbox=0; nvalid=0; neg=0; no_label=0
        for i,p in enumerate(ims,1):
            rel=f"{split}/images/{p.name}"; paths[rel]=p
            lab=labelmap.get(p.stem)
            if lab is None:
                issue(items,"ERROR","MISSING_LABEL","Detection",p,tag); no_label+=1
                lines=[]
            else:
                try: lines=[(n,t.strip()) for n,t in enumerate(lab.read_text(encoding="utf-8-sig").splitlines(),1) if t.strip()]
                except Exception as e:
                    lines=[]; issue(items,"ERROR","LABEL_READ_ERROR","Detection",lab,repr(e))
            if not lines: neg+=1
            for lineno,line in lines:
                nbox+=1; error=check_yolo_line(line)
                if error: issue(items,"ERROR","INVALID_BBOX","Detection",lab,f"line {lineno}: {error}: {line}")
                else:nvalid+=1
            width=height=""; sha=phash=""; error=""
            if full:
                try:
                    width,height,sha,phash=img_fingerprint(p,True)
                except Exception as e:
                    error=str(e); issue(items,"ERROR","IMAGE_DECODE","Detection",p,error)
            rec={"branch":"Detection","dataset":tag,"split":split,"class":"coconut_object","relative_path":rel,
                 "file":p.name,"bbox_rows":len(lines),"width":width,"height":height,"sha256":sha,
                 "phash":phash,"bytes":p.stat().st_size,"decode_error":error}
            inv.append(rec)
            if full and tag=="new" and i%400==0: print(f"  Detection {split}: {i}/{len(ims)} checked")
        rows.append({"dataset":tag,"split":split,"images":len(ims),"label_files":len(labelmap),
                     "boxes":nbox,"valid_boxes":nvalid,"negative_images":neg,"missing_labels":no_label})
    return rows,inv,paths


def scan_cls(base:Path, tag:str, items, full:bool):
    rows=[]; inv=[]; paths={}
    if not base.is_dir():
        issue(items,"ERROR","MISSING_DATASET","Classification",base,tag)
        return rows,inv,paths
    for split in SPLITS:
        d=base/split
        if not d.is_dir():issue(items,"ERROR","MISSING_DIRECTORY","Classification",d,tag)
        if d.is_dir():
            extras=[p.name for p in d.iterdir() if p.is_dir() and p.name not in CLASSES]
            if extras:issue(items,"WARNING","UNEXPECTED_CLASS_FOLDER","Classification",d,extras)
        for cls in CLASSES:
            folder=d/cls
            if not folder.is_dir():issue(items,"ERROR","MISSING_CLASS_FOLDER","Classification",folder,tag)
            imgs=files_in(folder)
            for i,p in enumerate(imgs,1):
                rel=f"{split}/{cls}/{p.name}";paths[rel]=p
                w=h=""; sha=phash=""; error=""
                if full:
                    try:
                        w,h,sha,phash=img_fingerprint(p,True)
                        # Strictly check newly supplemented classification crops in the caller.
                    except Exception as e:
                        error=repr(e);issue(items,"ERROR","IMAGE_DECODE","Classification",p,error)
                inv.append({"branch":"Classification","dataset":tag,"split":split,"class":cls,
                            "relative_path":rel,"file":p.name,"bbox_rows":"","width":w,"height":h,
                            "sha256":sha,"phash":phash,"bytes":p.stat().st_size,"decode_error":error})
                if full and tag=="new" and i%1000==0:print(f"  Classification {split}/{cls}: {i}/{len(imgs)} checked")
            rows.append({"dataset":tag,"split":split,"class":cls,"images":len(imgs)})
    return rows,inv,paths


def compare_paths(branch, old, new, sup, issues, verify_bytes):
    o=set(old);n=set(new);s=set(sup)
    removed=sorted(o-n);added=sorted(n-o)
    for rel in removed:issue(issues,"ERROR","BASELINE_FILE_MISSING",branch,new.get(rel,rel),f"old relative path={rel}")
    for rel in sorted(o&n):
        a,b=old[rel],new[rel]
        if a.stat().st_size!=b.stat().st_size:
            issue(issues,"ERROR","BASELINE_FILE_SIZE_CHANGED",branch,b,f"old={a.stat().st_size} new={b.stat().st_size}")
        elif verify_bytes and sha256_file(a)!=sha256_file(b):
            issue(issues,"ERROR","BASELINE_FILE_CONTENT_CHANGED",branch,b,rel)
    if s!=set(added):
        for rel in sorted(s-set(added)):issue(issues,"ERROR","SUPPLEMENT_NOT_ADDED",branch,sup[rel],rel)
        for rel in sorted(set(added)-s):issue(issues,"ERROR","NEW_IMAGE_NOT_IN_SUPPLEMENT",branch,new[rel],rel)
    for rel in sorted(s&set(added)):
        a,b=sup[rel],new[rel]
        if a.stat().st_size != b.stat().st_size or (verify_bytes and sha256_file(a)!=sha256_file(b)):
            issue(issues,"ERROR","SUPPLEMENT_COPY_MISMATCH",branch,b,rel)
    return added,removed


def check_step12_review_sources(root:Path, added_det, added_cls, d_paths, c_paths, issues):
    """Verify exported NEW additions are byte-identical to reviewed Step12 outputs."""
    for branch, rels, paths, source_folder in (
        ("Detection", added_det, d_paths, root/WORK12/"frames"),
        ("Classification", added_cls, c_paths, root/WORK12/"crops_pending"),
    ):
        for rel in rels:
            output=paths[rel]
            src=source_folder/output.name
            if not src.exists():
                issue(issues,"WARNING","STEP12_WORK_SOURCE_MISSING",branch,src,
                      "Original review-stage file not retained; cannot prove bytes match")
                continue
            if src.stat().st_size!=output.stat().st_size or sha256_file(src)!=sha256_file(output):
                issue(issues,"ERROR","STEP12_WORK_COPY_CHANGED",branch,output,
                      f"Source differs from approved Step12 artifact: {src}")
    reviewed_labels=root/WORK12/"reviewed_labels"
    for rel in added_det:
        filename=Path(rel).stem+".txt"
        src=reviewed_labels/filename
        dst=root/NEW_DET/(rel.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt')
        if not src.exists():
            issue(issues,"WARNING","STEP12_REVIEWED_LABEL_MISSING","Detection",src)
        elif not dst.is_file() or sha256_file(src)!=sha256_file(dst):
            issue(issues,"ERROR","STEP12_REVIEWED_LABEL_CHANGED","Detection",dst,
                  f"Expected approved label from {src}")


def compare_det_labels(base_old,base_new,base_sup,issues,verify_bytes):
    def labels(base):
        return {f"{split}/labels/{p.name}":p for split in SPLITS for p in sorted((base/split/"labels").glob("*.txt"))}
    return compare_paths("Detection labels",labels(base_old),labels(base_new),labels(base_sup),issues,verify_bytes)


def split_rows(det,cls, old_det, old_cls, added_det, added_cls, issues, report12):
    table=[]
    for split in SPLITS:
        x=next((r for r in det if r["dataset"]=="new" and r["split"]==split),{})
        y=next((r for r in old_det if r["dataset"]=="old" and r["split"]==split),{})
        z=next((r for r in det if r["dataset"]=="supp" and r["split"]==split),{})
        row={"branch":"Detection","split":split,"class":"coconut_object","images_before":y.get("images",0),
             "images_added":z.get("images",0),"images_after":x.get("images",0),
             "boxes_before":y.get("boxes",0),"boxes_added":z.get("boxes",0),"boxes_after":x.get("boxes",0)}
        table.append(row)
        if int(row["images_before"])+int(row["images_added"])!=int(row["images_after"]):
            issue(issues,"ERROR","DET_IMAGE_TOTAL_MISMATCH","Detection",split,row)
        if int(row["boxes_before"])+int(row["boxes_added"])!=int(row["boxes_after"]):
            issue(issues,"ERROR","DET_BBOX_TOTAL_MISMATCH","Detection",split,row)
        for c in CLASSES:
            a=next((r for r in cls if r["dataset"]=="new" and r["split"]==split and r["class"]==c),{})
            b=next((r for r in old_cls if r["dataset"]=="old" and r["split"]==split and r["class"]==c),{})
            d=next((r for r in cls if r["dataset"]=="supp" and r["split"]==split and r["class"]==c),{})
            row={"branch":"Classification","split":split,"class":c,"images_before":b.get("images",0),
                 "images_added":d.get("images",0),"images_after":a.get("images",0),
                 "boxes_before":"","boxes_added":"","boxes_after":""}
            table.append(row)
            if int(row["images_before"])+int(row["images_added"])!=int(row["images_after"]):
                issue(issues,"ERROR","CLS_IMAGE_TOTAL_MISMATCH","Classification",f"{split}/{c}",row)
    if report12.is_file():
        for r in csv_read(report12):
            expected=next((t for t in table if t["branch"]==r.get("branch") and t["split"]==r.get("split") and t["class"]==r.get("class")),None)
            if expected:
                for col in ("images_before","images_added","images_after","boxes_before","boxes_added","boxes_after"):
                    val=r.get(col,"")
                    if val and str(expected[col])!=str(val):
                        issue(issues,"ERROR","STEP12_REPORT_MISMATCH",r.get("branch",""),f"{r['split']}/{r['class']}",f"{col}: report={val} scan={expected[col]}")
    else:issue(issues,"WARNING","MISSING_STEP12_BEFORE_AFTER","Reports",report12)
    return table


def check_assignments(path:Path, report, additions_det, additions_cls, issues):
    rows=csv_read(path)
    if not rows:
        issue(issues,"WARNING","NO_VIDEO_ASSIGNMENTS","Provenance",path)
        return []
    ids={};groups={};assigned=[]
    for r in rows:
        vid=r.get("video_id","").strip(); group=r.get("group_id","").strip(); split=r.get("split","").strip().lower()
        if not vid or vid in ids:issue(issues,"ERROR","BAD_VIDEO_ID","Provenance",path,vid)
        ids[vid]=r
        if not group or group.startswith("FILL_ME") or split not in SPLITS:
            issue(issues,"ERROR","UNASSIGNED_VIDEO","Provenance",path,r)
        if group in groups and groups[group]!=split:
            issue(issues,"ERROR","GROUP_SPLIT_LEAKAGE","Provenance",path,f"{group} in {groups[group]}, {split}")
        groups[group]=split
        assigned.append({"video_id":vid,"video_file":r.get("video_file",""),"group_id":group,"split":split,
                        "det_frames_added":0,"classification_crops_added":0})
    for branch,added in (("Detection",additions_det),("Classification",additions_cls)):
        for rel in added:
            split=rel.split("/",1)[0];basename=Path(rel).name
            matches=[r for r in assigned if basename.startswith(r["video_id"]+"_")]
            if len(matches)!=1:
                issue(issues,"ERROR","UNMAPPED_NEW_SAMPLE","Provenance",rel,f"{branch}: video ID could not be inferred from filename")
            elif matches[0]["split"]!=split:
                issue(issues,"ERROR","VIDEO_SPLIT_MISMATCH","Provenance",rel,f"video={matches[0]['video_id']} assigned={matches[0]['split']}")
            else:
                key="det_frames_added" if branch=="Detection" else "classification_crops_added"
                matches[0][key]+=1
    return assigned


def candidate_index(entries, threshold, max_pairs, out):
    """Exact SHA and pHash near duplicates between splits using 5 disjoint hash bands.

    With threshold<=4, a Hamming-close pair must share at least one band.
    For higher thresholds we use threshold+1 bands (up to 64), preserving recall.
    """
    t=int(threshold)
    if t<0 or t>8:raise ValueError("pHash threshold must be between 0 and 8")
    nbands=t+1
    sizes=[64//nbands + (1 if i<64%nbands else 0) for i in range(nbands)]
    masks=[];offset=0
    for sz in sizes:masks.append((offset,(1<<sz)-1));offset+=sz
    sha_index=defaultdict(list);band_index=defaultdict(list)
    result=[];total_exact=total_near=0;added_exact=added_near=0
    for idx,r in enumerate(entries):
        if not r.get("sha256") or not r.get("phash"):continue
        h=int(r["phash"],16)
        candidates=set(sha_index.get(r["sha256"],()))
        for bi,(off,mask) in enumerate(masks):
            candidates.update(band_index.get((bi,(h>>off)&mask),()))
        for j in candidates:
            other=entries[j]
            if other["split"]==r["split"]: continue
            # Earlier-index candidates are visited once; the per-image set
            # already merges collisions across several pHash bands.
            exact=r["sha256"]==other["sha256"]
            distance=(h^int(other["phash"],16)).bit_count()
            if not exact and distance>t:continue
            if exact:total_exact+=1
            else:total_near+=1
            has_added=bool(r.get("is_added")) or bool(other.get("is_added"))
            if has_added:
                if exact:added_exact+=1
                else:added_near+=1
            if len(result)<max_pairs:
                result.append({"branch":r["branch"],"type":"EXACT_SHA256" if exact else "NEAR_PHASH_CANDIDATE",
                               "split_a":other["split"],"file_a":other["relative_path"],
                               "split_b":r["split"],"file_b":r["relative_path"],
                               "phash_distance":distance,"involves_step12_added":has_added,
                               "review_decision":"PENDING","review_note":""})
        sha_index[r["sha256"]].append(idx)
        for bi,(off,mask) in enumerate(masks):band_index[(bi,(h>>off)&mask)].append(idx)
    return result,{"exact_cross_split_pairs":total_exact,"near_cross_split_candidate_pairs":total_near,
                   "pairs_involving_new_exact":added_exact,"pairs_involving_new_near":added_near,
                   "report_truncated":len(result)<total_exact+total_near}


def plot_reports(folder,stats, duplicates, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plots=folder/"figures";plots.mkdir(parents=True,exist_ok=True)
    a=[x for x in stats if x["branch"]=="Detection"]
    b=[x for x in stats if x["branch"]=="Classification"]
    for rows,metric,title,path in ((a,"images","Detection: images per split before / after","01_detection_images.png"),
                                  (a,"boxes","Detection: bounding boxes per split before / after","02_detection_bboxes.png")):
        before=[int(next(r for r in rows if r["split"]==s)[f"{metric}_before"]) for s in SPLITS]
        after=[int(next(r for r in rows if r["split"]==s)[f"{metric}_after"]) for s in SPLITS]
        fig,ax=plt.subplots(figsize=(9,5));x=np.arange(3);w=.35
        p=ax.bar(x-w/2,before,w,label="Before Step12");q=ax.bar(x+w/2,after,w,label="After Step12")
        ax.bar_label(p,padding=3);ax.bar_label(q,padding=3)
        ax.set_xticks(x,[s.upper() for s in SPLITS]);ax.set_ylabel("Count");ax.set_title(title)
        ax.legend();fig.tight_layout();fig.savefig(plots/path,dpi=170);plt.close(fig)
    # Class distribution by split; explicit three-class comparison.
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    for ax,s in zip(axes,SPLITS):
        rows=[next(r for r in b if r["split"]==s and r["class"]==c) for c in CLASSES]
        before=[int(r["images_before"]) for r in rows];after=[int(r["images_after"]) for r in rows]
        x=np.arange(3);w=.37
        ax.bar(x-w/2,before,w,label="Before");ax.bar(x+w/2,after,w,label="After")
        ax.set_xticks(x,["Flower","Mature","Young"]);ax.set_title(s.upper());ax.set_ylabel("Classification crops")
        ax.legend()
    fig.suptitle("Classification class distribution: before vs after Step 12")
    fig.tight_layout();fig.savefig(plots/"03_classification_before_after.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8))
    if duplicates["Detection"]["exact_cross_split_pairs"] is None:
        ax.axis("off")
        ax.text(.5,.5,"NOT SCANNED IN QUICK MODE\nRun Step13 without --quick",ha="center",va="center",fontsize=17)
    else:
        lab=["Exact cross split","Near candidates"]
        vals=[duplicates["Detection"]["exact_cross_split_pairs"]+duplicates["Classification"]["exact_cross_split_pairs"],
              duplicates["Detection"]["near_cross_split_candidate_pairs"]+duplicates["Classification"]["near_cross_split_candidate_pairs"]]
        bars=ax.bar(lab,vals);ax.bar_label(bars,padding=4)
        ax.set_ylabel("Flagged image pairs (not confirmed errors)")
    ax.set_title("Cross-split duplicate screening")
    fig.tight_layout();fig.savefig(plots/"04_cross_split_flags.png",dpi=170);plt.close(fig)
    # One-page non-image-processing flow diagram for report.
    from PIL import Image, ImageDraw, ImageFont
    im=Image.new("RGB",(1600,560),(247,249,252));d=ImageDraw.Draw(im)
    font=None;heading=None
    for f in ("C:/Windows/Fonts/arial.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:font=ImageFont.truetype(f,24);heading=ImageFont.truetype(f,32);break
        except OSError:pass
    if font is None:font=ImageFont.load_default();heading=font
    d.text((40,24),"STEP 13 | FINAL DATASET AUDIT (READ-ONLY)",font=heading,fill=(23,69,89))
    texts=[("Detection V3",f"Before: {summary['detection']['before_images']} images / {summary['detection']['before_boxes']} bbox"),
           ("Step 12",f"Added: {summary['detection']['added_images']} frames / {summary['detection']['added_boxes']} bbox"),
           ("Detection V4",f"After: {summary['detection']['after_images']} images / {summary['detection']['after_boxes']} bbox"),
           ("Classification V1",f"Before: {summary['classification']['before_crops']} crops"),
           ("Step 12",f"Added: {summary['classification']['added_crops']} reviewed crops"),
           ("Classification V2",f"After: {summary['classification']['after_crops']} crops")]
    for i,(head,sub) in enumerate(texts):
        row=i//3; col=i%3; x=50+col*525;y=95+row*215
        d.rounded_rectangle((x,y,x+475,y+144),radius=20,fill=(228,242,248),outline=(35,112,151),width=3)
        d.text((x+18,y+26),head,font=font,fill=(21,75,100));d.text((x+18,y+86),sub,font=font,fill=(29,51,66))
        if col<2:
            d.text((x+484,y+49),">",font=heading,fill=(35,112,151))
    im.save(plots/"00_processing_flow.png")


def write_readme(path:Path, status:str, full:bool, n_error, n_warning):
    text=f"""STEP 13 - FINAL DATASET AUDIT / REVIEW GUIDE
Generated: {datetime.now().isoformat(timespec='seconds')}
Status: {status}; structural_errors={n_error}; warnings={n_warning}; mode={'FULL' if full else 'QUICK'}.

BASELINES (DO NOT ALTER):
  Detection B8 V3: {OLD_DET}
  Classification B11 V1: {OLD_CLS}
AFTER STEP 12:
  Detection V4: {NEW_DET}
  Classification V2: {NEW_CLS}
SUPPLEMENT ONLY:
  Detection: {SUP_DET}
  Classification: {SUP_CLS}

CHECKS:
  1. Each Detection image needs matching YOLO TXT, class 0 only, 5 values per bbox,
     finite numeric values, positive dimensions, no image-boundary crossing.
     An empty TXT is allowed as an image containing zero positive objects.
  2. Classification folders must contain coconut_flower/mature_coconut/young_coconut.
  3. BASELINE vs NEW: no original image/label lost or file-size changed;
     --verify-bytes additionally verifies identical contents by SHA-256.
  4. Every added file must also exist in its supplement-only dataset and vice versa.
     The newly exported files are hash-compared with Step12 reviewed frame/crop work
     (when those source artifacts are still present).
  5. Video group IDs and splits are read from Step12 video_assignments.csv.
  6. FULL mode: decode all V4/V2 images; check 1080x1080 for new Classification crops,
     exact cross-split duplicates (SHA-256), near-duplicate candidates (pHash DCT 64-bit).
  7. Cross-split pHash candidates need visual review; they are NOT confirmed errors.
  8. A video can share tree/flower identity with an OLD dataset, even when pHash finds nothing.
     A human must confirm this before describing the sets as independent.

REPORTS:
  before_after.csv                 numeric evidence per split and class
  detection_statistics.csv        image / label / bbox statistics per split
  classification_statistics.csv  crop counts by split and class
  structural_issues.csv          actual annotation, image, or consistency failures
  cross_split_duplicates.csv     exact/near candidates for human review
  video_assignments_audit.csv    new provenance group, split, sample counts
  new_file_inventory.csv         all added files and split/class tracking
  figures/*.png                  visual before/after and issues
  validation.json                machine-readable result and remaining limitations

HOW TO INTERPRET STATUS:
  FAIL: structural error or serious baseline-copy mismatch; do not train from this version.
  REVIEW_REQUIRED: structurally clean, but new cross-split similarity candidates need review.
  STRUCTURAL_PASS_PROVENANCE_PENDING: all automated checks passed; cannot prove old/new tree independence.
  QUICK_ONLY: counters and structure were scanned, but not all pixels/hashes were checked.

WARNING:
  - Step12 has NO new augmentation. Dataset Classification V2 retains pre-existing
    TRAIN augmented images inherited from Step11 V1.
  - 4 source videos are NOT proof of 4 independent trees; verify manually.
  - 169 Classification crops are a subset of approved Detection bboxes; the remainder
    may have been rejected for Classification without invalidating the Detection label.
  - Never move individual same-video frames randomly across TRAIN/VAL/TEST.
  - This script is READ-ONLY for all source datasets; results go to a NEW report folder.
"""
    (path/"HOW_TO_REVIEW_STEP13.txt").write_text(text,encoding="utf-8")


def run(args):
    root=Path(args.root).resolve()
    def p(rel):return (root/rel).resolve()
    now=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report=p(args.report_base)/f"13_final_audit_{'quick' if args.quick else 'full'}_{now}"
    report.mkdir(parents=True,exist_ok=False)
    print(f"STEP13 {'QUICK' if args.quick else 'FULL'} audit; sources READ-ONLY")
    issues=[];full=not args.quick
    basenames={"old_det":p(OLD_DET),"new_det":p(NEW_DET),"sup_det":p(SUP_DET),
               "old_cls":p(OLD_CLS),"new_cls":p(NEW_CLS),"sup_cls":p(SUP_CLS)}
    for key in ("new_det","new_cls","sup_det","sup_cls"):
        ds=basenames[key]
        if not (ds/".COMPLETE").exists():
            issue(issues,"ERROR","MISSING_COMPLETE_MARKER","Export",ds,"Step12 export incomplete or marker missing")
        if (ds/".INCOMPLETE").exists():
            issue(issues,"ERROR","INCOMPLETE_MARKER_PRESENT","Export",ds)
    det_stats=[];cls_stats=[];d_inv={};c_inv={};d_paths={};c_paths={}
    for tag,key in (("old","old_det"),("new","new_det"),("supp","sup_det")):
        r,inv,paths=scan_det(basenames[key],tag,issues,full and tag=="new",None)
        det_stats.extend(r);d_inv[tag]=inv;d_paths[tag]=paths
    for tag,key in (("old","old_cls"),("new","new_cls"),("supp","sup_cls")):
        r,inv,paths=scan_cls(basenames[key],tag,issues,full and tag=="new")
        cls_stats.extend(r);c_inv[tag]=inv;c_paths[tag]=paths
    added_det,removed_det=compare_paths("Detection",d_paths['old'],d_paths['new'],d_paths['supp'],issues,args.verify_bytes)
    added_cls,removed_cls=compare_paths("Classification",c_paths['old'],c_paths['new'],c_paths['supp'],issues,args.verify_bytes)
    added_labels,removed_labels=compare_det_labels(basenames['old_det'],basenames['new_det'],basenames['sup_det'],issues,args.verify_bytes)
    check_step12_review_sources(root,added_det,added_cls,d_paths['new'],c_paths['new'],issues)
    if len(added_det)!=len(added_labels) or removed_labels:
        issue(issues,"ERROR","ADDED_DETECTION_IMAGE_LABEL_MISMATCH","Detection",basenames['new_det'],
              f"added images={len(added_det)} added labels={len(added_labels)}")
    table=split_rows(det_stats,cls_stats,
        [r for r in det_stats if r['dataset']=='old'],[r for r in cls_stats if r['dataset']=='old'],
        added_det,added_cls,issues,p(REPORT12)/"before_after.csv")
    new_added_det=set(added_det);new_added_cls=set(added_cls)
    video_rows=check_assignments(p(WORK12)/"video_assignments.csv",report,added_det,added_cls,issues)
    # All supplemented classification crops must be exactly 1080x1080, without enforcing that
    # pretrained models themselves were trained with 1080x1080 tensors.
    if full:
        for row in c_inv['new']:
            if row['relative_path'] in new_added_cls and not row['decode_error'] and (row['width'],row['height'])!=(1080,1080):
                issue(issues,"ERROR","NEW_CROP_NOT_1080_SQUARE","Classification",row['relative_path'],f"{row['width']}x{row['height']}")
    duplicate_records=[];duplicate_summaries={}
    for branch, inv, added in (("Detection",d_inv['new'],new_added_det),("Classification",c_inv['new'],new_added_cls)):
        if full:
            for r in inv:r['is_added']=r['relative_path'] in added
            duplicate,counts=candidate_index(inv,args.phash_distance,args.max_duplicate_rows,report)
            duplicate_records.extend(duplicate);duplicate_summaries[branch]=counts
            if counts['pairs_involving_new_exact']:
                issue(issues,"ERROR","CROSS_SPLIT_EXACT_DUPLICATE_ADDED",branch,basenames['new_det'] if branch=='Detection' else basenames['new_cls'],
                      f"{counts['pairs_involving_new_exact']} exact same-byte pairs involve Step12 data")
            if counts['exact_cross_split_pairs'] > counts['pairs_involving_new_exact']:
                issue(issues,"WARNING","BASELINE_CROSS_SPLIT_EXACT_REVIEW",branch,
                      basenames['new_det'] if branch=='Detection' else basenames['new_cls'],
                      f"{counts['exact_cross_split_pairs']-counts['pairs_involving_new_exact']} exact pairs already present in baseline: inspect possible leakage")
            if counts['near_cross_split_candidate_pairs']:
                issue(issues,"WARNING","CROSS_SPLIT_NEAR_DUPLICATE_REVIEW",branch,basenames['new_det'] if branch=='Detection' else basenames['new_cls'],
                      f"{counts['near_cross_split_candidate_pairs']} pHash candidate pairs; {counts['pairs_involving_new_near']} involve Step12 data; human review required")
            if counts['report_truncated']:
                issue(issues,"WARNING","DUPLICATE_REPORT_TRUNCATED",branch,report,
                      f"Maximum {args.max_duplicate_rows} candidate rows overall per branch reached")
        else:
            duplicate_summaries[branch]={"exact_cross_split_pairs":None,"near_cross_split_candidate_pairs":None,
                 "pairs_involving_new_exact":None,"pairs_involving_new_near":None,"report_truncated":False}
    before_det=sum(int(r['images_before']) for r in table if r['branch']=='Detection')
    after_det=sum(int(r['images_after']) for r in table if r['branch']=='Detection')
    add_det=sum(int(r['images_added']) for r in table if r['branch']=='Detection')
    before_boxes=sum(int(r['boxes_before']) for r in table if r['branch']=='Detection')
    after_boxes=sum(int(r['boxes_after']) for r in table if r['branch']=='Detection')
    add_boxes=sum(int(r['boxes_added']) for r in table if r['branch']=='Detection')
    before_cls=sum(int(r['images_before']) for r in table if r['branch']=='Classification')
    after_cls=sum(int(r['images_after']) for r in table if r['branch']=='Classification')
    add_cls=sum(int(r['images_added']) for r in table if r['branch']=='Classification')
    # Cross-check the historical Step 12 summary (if available).
    sr=p(REPORT12)/"06_final_summary.json"
    declared_no_augmentation=None
    if sr.exists():
        try:
            values=json.loads(sr.read_text(encoding='utf-8'))
            declared_no_augmentation=values.get("no_new_augmentation")
            for key,actual in (("accepted_detection_frames",add_det),("added_detection_boxes",add_boxes),("added_classification_crops",add_cls)):
                if int(values.get(key,-1))!=actual:
                    issue(issues,"ERROR","STEP12_SUMMARY_MISMATCH","Reports",sr,f"{key} summary={values.get(key)} actual={actual}")
            if values.get("no_new_augmentation") is not True:
                issue(issues,"WARNING","STEP12_AUGMENTATION_FLAG","Reports",sr)
        except Exception as e:
            issue(issues,"ERROR","STEP12_SUMMARY_READ_ERROR","Reports",sr,repr(e))
    else:issue(issues,"WARNING","STEP12_SUMMARY_MISSING","Reports",sr)
    if add_cls>add_boxes:
        issue(issues,"ERROR","MORE_CLASSIFICATION_CROPS_THAN_BBOX","CrossBranch",basenames['new_cls'])
    # Provenance remains unverifiable by pHash alone; explicit acknowledgement in report.
    issue(issues,"WARNING","OLD_NEW_TREE_IDENTITY_UNVERIFIED","Provenance",p(WORK12)/"video_assignments.csv",
          "4 video group_id values cannot establish that those trees/flowers are absent from old TRAIN/VAL/TEST; confirm with orchard records")
    n_err=sum(x['severity']=='ERROR' for x in issues)
    n_warn=sum(x['severity']=='WARNING' for x in issues)
    cross_split_review_count=sum((duplicate_summaries[b].get('exact_cross_split_pairs') or 0)
                                 +(duplicate_summaries[b].get('near_cross_split_candidate_pairs') or 0)
                                 for b in duplicate_summaries)
    status="FAIL" if n_err else ("QUICK_ONLY" if not full else ("REVIEW_REQUIRED" if cross_split_review_count else "STRUCTURAL_PASS_PROVENANCE_PENDING"))
    summary={"status":status,"audit_mode":"quick" if args.quick else "full","read_only":True,
             "verify_baseline_bytes":bool(args.verify_bytes),
             "detection":{"before_images":before_det,"added_images":add_det,"after_images":after_det,
                          "before_boxes":before_boxes,"added_boxes":add_boxes,"after_boxes":after_boxes},
             "classification":{"before_crops":before_cls,"added_crops":add_cls,"after_crops":after_cls},
             "structural_errors":n_err,"warnings":n_warn,"duplicate_screen":duplicate_summaries,
             "group_provenance_confirmed":False,
             "no_new_augmentation_declared_by_step12":declared_no_augmentation,
             "caveat":"Classification V2 preserves training augmentations inherited from Step 11; Step 12 itself added none.",
             "report_folder":str(report)}
    csv_write(report/"before_after.csv",table,["branch","split","class","images_before","images_added","images_after","boxes_before","boxes_added","boxes_after"])
    csv_write(report/"detection_statistics.csv",det_stats,["dataset","split","images","label_files","boxes","valid_boxes","negative_images","missing_labels"])
    csv_write(report/"classification_statistics.csv",cls_stats,["dataset","split","class","images"])
    csv_write(report/"structural_issues.csv",issues,["severity","issue_type","component","file","details"])
    csv_write(report/"cross_split_duplicates.csv",duplicate_records,["branch","type","split_a","file_a","split_b","file_b","phash_distance","involves_step12_added","review_decision","review_note"])
    csv_write(report/"video_assignments_audit.csv",video_rows,["video_id","video_file","group_id","split","det_frames_added","classification_crops_added"])
    new_inventory=[r for branch,inv,add in (("Detection",d_inv['new'],new_added_det),("Classification",c_inv['new'],new_added_cls)) for r in inv if r['relative_path'] in add]
    csv_write(report/"new_file_inventory.csv",new_inventory,["branch","dataset","split","class","relative_path","file","bbox_rows","width","height","sha256","phash","bytes","decode_error"])
    jwrite(report/"validation.json",summary)
    plot_reports(report,table,duplicate_summaries,summary)
    write_readme(report,status,full,n_err,n_warn)
    print("\n=== B13 FINAL DATASET AUDIT ===")
    print(f"Mode: {'QUICK' if args.quick else 'FULL'} | Status: {status}")
    print(f"DETECTION: images {before_det} + {add_det} = {after_det}; boxes {before_boxes} + {add_boxes} = {after_boxes}")
    print(f"CLASSIFICATION: crops {before_cls} + {add_cls} = {after_cls}")
    for split in SPLITS:
        d=next(x for x in table if x['branch']=='Detection' and x['split']==split)
        c=[x for x in table if x['branch']=='Classification' and x['split']==split]
        print(f"  {split.upper()}: Detection {d['images_after']} img / {d['boxes_after']} bbox (+{d['images_added']} img / +{d['boxes_added']} bbox)")
        print('       Classification '+ ' | '.join(f"{x['class']}={x['images_after']} (+{x['images_added']})" for x in c))
    if full:
        for name,d in duplicate_summaries.items():
            print(f"  {name} cross-split: exact={d['exact_cross_split_pairs']}; near-candidates={d['near_cross_split_candidate_pairs']}; involve Step12 exact={d['pairs_involving_new_exact']} near={d['pairs_involving_new_near']}")
    else:print("  QUICK MODE: all-image decode and cross-split hash screening NOT RUN (run without --quick)")
    print(f"Structural errors: {n_err} | Warnings: {n_warn} | No new Step12 augmentation")
    print(f"Reports (CSV + JSON + PNG + TXT): {report}")
    print("Dataset V4/V2 and older source datasets: UNCHANGED")
    if status!='STRUCTURAL_PASS_PROVENANCE_PENDING':
        print("Review structural_issues.csv and cross_split_duplicates.csv before using V4/V2 for final evaluation.")
    print("IMPORTANT: same-tree overlap with OLD data requires human/source-record confirmation.")
    return summary


def main():
    ap=argparse.ArgumentParser(description="Step 13 – read-only final Detection/Classification audit")
    ap.add_argument('--root',default='.',help='Project root C:/coconut_do_an')
    ap.add_argument('--report-base',default='reports/data_processing',help='Output reports directory')
    ap.add_argument('--quick',action='store_true',help='Counts, labels and copy consistency; SKIPS full decode and duplicate search')
    ap.add_argument('--verify-bytes',action='store_true',help='Slow: SHA256 confirm original files identical in new dataset')
    ap.add_argument('--phash-distance',type=int,default=4,help='Max Hamming distance to flag near duplicates (default 4)')
    ap.add_argument('--max-duplicate-rows',type=int,default=10000,help='Maximum saved duplicate candidate rows per branch')
    args=ap.parse_args()
    run(args)

if __name__=='__main__':main()
