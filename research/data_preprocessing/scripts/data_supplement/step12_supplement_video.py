"""B12 -- Supplement 4 orchard videos for Detection (1 class) and Classification (3 classes).

Run from project root: python -m scripts.data_supplement.step12_supplement_video <command>
No offline augmentation. No source dataset modifications. All annotations need human review.
Requirements: opencv-python, pillow, numpy, matplotlib, pyyaml, ultralytics,
              torch, torchvision (the last three only needed for model commands).
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont

CLASSES = ("coconut_flower", "mature_coconut", "young_coconut")
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ROOT = Path("data/data_bo_sung")
WORK = ROOT / "step12_work"
REPORT = Path("reports/data_processing/12_video_supplement")
OLD_DET = Path("data/detection/processed/dataset_split_one_class_v3")
OLD_CLS = Path("data/classification/processed/dataset_classification_augmented_v1")
NEW_DET = Path("data/detection/processed/dataset_split_one_class_v4")
NEW_CLS = Path("data/classification/processed/dataset_classification_augmented_v2")
SUP_DET = Path("data/detection/processed/dataset_supplement_v1")
SUP_CLS = Path("data/classification/processed/dataset_supplement_v1")


def ensure(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict], columns: list[str]):
    ensure(path.parent)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, data):
    ensure(path.parent)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def log_event(stage: str, info: dict):
    path = REPORT / "pipeline_events.jsonl"
    ensure(path.parent)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), "stage": stage, **info}, ensure_ascii=False) + "\n")


def image_hash(img: np.ndarray) -> int:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    spectrum = cv2.dct(small)[:8, :8]
    values = spectrum.flatten()
    median = np.median(values[1:])
    bits = values > median
    h = 0
    for val in bits:
        h = (h << 1) | int(val)
    return h


def hdist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def quality(img: np.ndarray):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (min(640, gray.shape[1]), min(640, gray.shape[0])))
    return float(cv2.Laplacian(small, cv2.CV_64F).var()), float(small.mean())


def save_contact(path: Path, paths: list[Path], cols=4, cell=(320, 260), max_items=24):
    subset = paths[:max_items]
    if not subset:
        return
    rows = (len(subset) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell[0], rows * cell[1]), "#1d2734")
    draw = ImageDraw.Draw(sheet)
    for i, p in enumerate(subset):
        try:
            with Image.open(p) as im:
                im = ImageOps.contain(im.convert("RGB"), (cell[0] - 12, cell[1] - 42))
                x = (i % cols) * cell[0] + (cell[0] - im.width) // 2
                y = (i // cols) * cell[1] + 7
                sheet.paste(im, (x, y))
            label = p.name[:45]
            draw.text(((i % cols) * cell[0] + 8, (i // cols) * cell[1] + cell[1] - 30), label, fill="white")
        except Exception:
            continue
    ensure(path.parent)
    sheet.save(path)


def save_bar(path: Path, title: str, groups: list[str], series: dict[str, list[int]]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ensure(path.parent)
    fig, ax = plt.subplots(figsize=(max(8, len(groups) * 1.3), 5))
    x = np.arange(len(groups))
    width = .8 / max(1, len(series))
    for j, (label, values) in enumerate(series.items()):
        ax.bar(x - .4 + (j + .5) * width, values, width, label=label)
    ax.set_xticks(x, groups, rotation=20, ha="right")
    ax.set_title(title)
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



def save_workflow_png(path: Path):
    """Static evidence diagram, also produced in the user's reports folder."""
    if path.exists():
        return
    ensure(path.parent)
    img=Image.new("RGB",(1900,780),(247,249,252))
    d=ImageDraw.Draw(img)
    font=None;heading=None
    for family in ("arial.ttf","C:/Windows/Fonts/arial.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            font=ImageFont.truetype(family,24)
            heading=ImageFont.truetype(family,34)
            break
        except OSError:
            pass
    if font is None:
        font=ImageFont.load_default();heading=font
    d.text((55,28),"STEP 12 | NEW VIDEO DATA SUPPLEMENT - NO AUGMENTATION",fill=(18,68,91),font=heading)
    steps=[("4 orchard videos","Source IDs"),("Extract frames","Review duplicates"),
           ("YOLO 1 class","Box proposals"),("Manual bbox review","Fix / add / remove"),
           ("Square crop 1080","20% context"),("ResNet101 suggestion","3 classes"),
           ("Manual class review","Confirm labels"),("Assign by tree/video","Prevent leakage")]
    bw,bh=395,140
    xs=[70,540,1010,1480]
    for i,(line1,line2) in enumerate(steps):
        row=i//4
        pos=i%4 if row==0 else 3-(i%4)
        x=xs[pos]
        y=140+row*245
        d.rounded_rectangle((x,y,x+bw,y+bh),radius=20,fill=(228,242,248),outline=(37,114,146),width=3)
        d.text((x+23,y+34),line1,fill=(17,72,96),font=font)
        d.text((x+23,y+78),line2,fill=(65,90,100),font=font)
        if i<7:
            n=i+1
            nrow=n//4
            npos=n%4 if nrow==0 else 3-(n%4)
            nx=xs[npos];ny=140+nrow*245
            if row==nrow:
                a=(x+bw+8,y+70) if nx>x else (x-8,y+70)
                b=(nx-8,ny+70) if nx>x else (nx+bw+8,ny+70)
            else:
                a=(x+bw//2,y+bh+8);b=(nx+bw//2,ny-8)
            d.line((a,b),fill=(37,114,146),width=5)
            d.ellipse((b[0]-7,b[1]-7,b[0]+7,b[1]+7),fill=(37,114,146))
    d.rounded_rectangle((70,675,1830,747),radius=15,fill=(215,240,227),outline=(43,130,91),width=3)
    d.text((92,695),"OUTPUT: Detection V4 + Classification V2 + supplement-only sets | CSV / JSON / PNG | Original datasets unchanged",fill=(28,88,61),font=font)
    img.save(path)


def video_id(index: int, filename: str):
    suffix = hashlib.sha1(filename.encode("utf-8")).hexdigest()[:6]
    return f"video_{index:02d}_{suffix}"


def prepare(args):
    source = Path(args.videos)
    videos = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT) if source.exists() else []
    if not videos:
        raise RuntimeError(f"No input videos found directly inside {source}")
    if (WORK / "frame_manifest.csv").exists():
        raise FileExistsError(f"Frames already prepared. Keep previous run safe: {WORK}")
    frames_dir = ensure(WORK / "frames")
    rejected_dir = ensure(WORK / "rejected_near_duplicates")
    frame_log, videos_log = [], []
    for idx, vp in enumerate(videos, 1):
        vid = video_id(idx, vp.name)
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot decode video: {vp}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            cap.release()
            raise ValueError(f"Invalid FPS in video: {vp}")
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, int(round(fps * args.interval)))
        seen_hashes: list[int] = []
        counts = Counter()
        index = 0
        while True:
            ok, im = cap.read()
            if not ok:
                break
            if index % stride:
                index += 1
                continue
            score, brightness = quality(im)
            phash = image_hash(im)
            if seen_hashes and min(hdist(phash, h) for h in seen_hashes) <= args.near_dup_distance:
                decision = "SKIP_NEAR_DUPLICATE_WITHIN_VIDEO"
            elif score < args.blur_threshold:
                decision = "REVIEW_POSSIBLE_BLUR"  # Do not silently remove possibly useful flowers.
            else:
                decision = "KEEP"
            keep = decision != "SKIP_NEAR_DUPLICATE_WITHIN_VIDEO"
            filename = f"{vid}_frame_{index:08d}.jpg"
            if keep:
                cv2.imwrite(str(frames_dir / filename), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                seen_hashes.append(phash)
            else:
                # Keep proof of frames filtered as near duplicates for B12 reporting.
                cv2.imwrite(str(rejected_dir / filename), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            frame_log.append({"video_id":vid,"video_file":vp.name,"frame_idx":index,
                "time_s":round(index / fps, 3),"image":filename if keep else "","rejected_preview":filename if not keep else "",
                "sharpness":round(score, 3),"brightness":round(brightness, 3),
                "phash":f"{phash:016x}","decision":decision})
            counts[decision] += 1
            index += 1
        cap.release()
        videos_log.append({"video_id":vid,"video_file":vp.name,"group_id":"FILL_ME_" + vid,
            "split":"UNASSIGNED","video_frames":nframes,"fps":round(fps,2),
            "extracted_kept":counts["KEEP"] + counts["REVIEW_POSSIBLE_BLUR"],
            "near_duplicate_skipped":counts["SKIP_NEAR_DUPLICATE_WITHIN_VIDEO"],
            "blur_flagged":counts["REVIEW_POSSIBLE_BLUR"]})
    write_csv(WORK / "frame_manifest.csv", frame_log,
        ["video_id","video_file","frame_idx","time_s","image","rejected_preview","sharpness","brightness","phash","decision"])
    write_csv(WORK / "video_assignments.csv", videos_log,
        ["video_id","video_file","group_id","split","video_frames","fps","extracted_kept","near_duplicate_skipped","blur_flagged"])
    save_contact(REPORT / "figures/01_extracted_frames.png", sorted(frames_dir.glob("*.jpg")))
    save_contact(REPORT / "figures/01_rejected_duplicate_examples.png", sorted(rejected_dir.glob("*.jpg")))
    save_bar(REPORT / "figures/01_frames_by_video.png", "Extracted frames by video",
        [x["video_id"] for x in videos_log], {"Kept": [int(x["extracted_kept"]) for x in videos_log],
        "Duplicate skipped": [int(x["near_duplicate_skipped"]) for x in videos_log]})
    save_json(REPORT / "01_prepare_summary.json", {"video_count":len(videos),"videos":videos_log,
        "notes":["A quality flag is not a confirmed error.","Fill group_id and split in video_assignments.csv before export.",
                 "All related frames/crops must stay in the same split. No augmentation."]})
    log_event("prepare", {"videos":len(videos),"kept_frames":len(list(frames_dir.glob("*.jpg")))})
    print(f"PREPARE PASSED: videos={len(videos)} kept frames={len(list(frames_dir.glob('*.jpg')))}")
    print(f"EDIT SPLITS LATER: {WORK/'video_assignments.csv'}")


def box_xyxy_to_yolo(box, w, h):
    x1,y1,x2,y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid bbox: {box}")
    return [(x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h]


def yolo_to_xyxy(row, w, h):
    parts = row.strip().split()
    if len(parts) != 5 or parts[0] != "0":
        raise ValueError(f"Not a 1-class YOLO bbox: {row}")
    x,y,bw,bh = map(float, parts[1:])
    if bw <= 0 or bh <= 0:
        raise ValueError(f"Non-positive bbox: {row}")
    x1,y1,x2,y2 = (x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h
    if x1 < -.0001 or y1 < -.0001 or x2 > w+.0001 or y2 > h+.0001:
        raise ValueError(f"Out of image bbox: {row}")
    return (max(0,round(x1)),max(0,round(y1)),min(w,round(x2)),min(h,round(y2)))


def read_boxes(path: Path, w, h):
    if not path.exists():
        return []
    return [yolo_to_xyxy(line,w,h) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_boxes(path: Path, boxes, w, h):
    lines = []
    for x1,y1,x2,y2 in boxes:
        x1 = max(0,min(w,x1)); x2 = max(0,min(w,x2))
        y1 = max(0,min(h,y1)); y2 = max(0,min(h,y2))
        if x2-x1 < 2 or y2-y1 < 2:
            continue
        xywh = box_xyxy_to_yolo((x1,y1,x2,y2),w,h)
        lines.append("0 " + " ".join(f"{v:.8f}" for v in xywh))
    ensure(path.parent)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def detect(args):
    frames = sorted((WORK / "frames").glob("*.jpg"))
    if not frames:
        raise RuntimeError("No frames to detect. Run prepare first.")
    weights = Path(args.weights)
    if not weights.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {weights}")
    if (WORK / "detection_predictions.csv").exists():
        raise FileExistsError("Detection predictions already exist. Preserve this run.")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if len(model.names) != 1:
        raise ValueError(f"Expected 1-class YOLO checkpoint; got {model.names}")
    folder = ensure(WORK / "pred_labels")
    thumbs = ensure(WORK / "pred_previews")
    rows = []
    for path in frames:
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Could not decode frame: {path}")
        h,w = img.shape[:2]
        prediction = model.predict(source=img, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                                   verbose=False, device=args.device)[0]
        valid_boxes = []
        for b in prediction.boxes:
            if int(b.cls[0].item()) != 0:
                continue
            x1,y1,x2,y2 = b.xyxy[0].cpu().numpy().tolist()
            x1,y1,x2,y2 = max(0,round(x1)), max(0,round(y1)), min(w,round(x2)), min(h,round(y2))
            if x2 <= x1 or y2 <= y1:
                continue
            valid_boxes.append((x1,y1,x2,y2))
            rows.append({"image":path.name,"class_id":0,"confidence":round(float(b.conf[0]),5),
                         "x1":x1,"y1":y1,"x2":x2,"y2":y2})
        write_boxes(folder / (path.stem + ".txt"), valid_boxes, w,h)
        canvas = img.copy()
        for x1,y1,x2,y2 in valid_boxes:
            cv2.rectangle(canvas,(x1,y1),(x2,y2),(30,220,30),2)
        cv2.imwrite(str(thumbs / path.name),canvas)
    write_csv(WORK / "detection_predictions.csv", rows,
        ["image","class_id","confidence","x1","y1","x2","y2"])
    save_contact(REPORT / "figures/02_detection_proposals.png", sorted(thumbs.glob("*.jpg")))
    save_json(REPORT / "02_detection_summary.json", {"frames":len(frames),"predicted_bboxes":len(rows),
        "model":str(weights),"confidence_threshold":args.conf,"iou_threshold":args.iou,
        "note":"YOLO boxes are PROPOSALS. All frames need manual review."})
    log_event("detect", {"frames":len(frames),"predicted_bboxes":len(rows)})
    print(f"DETECT PASSED: {len(frames)} frames; {len(rows)} proposed bboxes. NOW RUN review-det")


class BoxEditor:
    def __init__(self, img, boxes):
        self.original = [tuple(b) for b in boxes]
        self.boxes = self.original.copy()
        self.history = []
        self.img = img
        h,w = img.shape[:2]
        scale = min(1180/w, 770/h,1)
        self.scale = scale
        self.preview = cv2.resize(img,(round(w*scale),round(h*scale)))
        self.drag = None

    def handle_mouse(self,event,x,y,flags,param):
        xx,yy = round(x/self.scale),round(y/self.scale)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = (xx,yy)
        if event == cv2.EVENT_LBUTTONUP and self.drag:
            x1,y1 = self.drag
            a,b,c,d = min(x1,xx),min(y1,yy),max(x1,xx),max(y1,yy)
            h,w = self.img.shape[:2]
            a,b,c,d=max(0,a),max(0,b),min(w,c),min(h,d)
            if c-a > 5 and d-b > 5:
                self.history.append(self.boxes.copy())
                self.boxes.append((a,b,c,d))
            self.drag = None
        if event == cv2.EVENT_RBUTTONDOWN:
            for i in range(len(self.boxes)-1,-1,-1):
                a,b,c,d = self.boxes[i]
                if a <= xx <= c and b <= yy <= d:
                    self.history.append(self.boxes.copy())
                    self.boxes.pop(i)
                    break

    def display(self, name):
        canvas = self.preview.copy()
        for i,(a,b,c,d) in enumerate(self.boxes):
            s=self.scale
            cv2.rectangle(canvas,(round(a*s),round(b*s)),(round(c*s),round(d*s)),(35,245,35),2)
            cv2.putText(canvas,str(i+1),(round(a*s),max(18,round(b*s)-5)),cv2.FONT_HERSHEY_SIMPLEX,.6,(35,245,35),2)
        cv2.putText(canvas,f"BOXES:{len(self.boxes)}  S=save  X=skip  U=undo  R=reset  Q=quit", (5,min(22,canvas.shape[0]-3)),
                    cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),2)
        cv2.imshow(name,canvas)


def box_iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(area_a+area_b-inter) if area_a+area_b-inter else 0


def bbox_change_records(image: str, predicted: list, reviewed: list):
    """Track annotation edits using geometry; review reason is action-level, not an invented scene fact."""
    changed=[]; matched_old=set();matched_new=set()
    pairs=sorted([(box_iou(a,b),i,j) for i,a in enumerate(predicted)
                 for j,b in enumerate(reviewed)],reverse=True)
    for iou,i,j in pairs:
        if iou < .10 or i in matched_old or j in matched_new:
            continue
        matched_old.add(i);matched_new.add(j)
        action="KEEP_BBOX" if tuple(predicted[i])==tuple(reviewed[j]) else "FIX_BBOX"
        changed.append({"image":image,"action":action,"before_xyxy":str(predicted[i]),
                        "after_xyxy":str(reviewed[j]),"reason":"Confirmed by human reviewer" if action=="KEEP_BBOX" else "Human-adjusted bbox geometry"})
    for i,box in enumerate(predicted):
        if i not in matched_old:
            changed.append({"image":image,"action":"REMOVE_BBOX","before_xyxy":str(box),
                            "after_xyxy":"","reason":"Human removed model proposal"})
    for j,box in enumerate(reviewed):
        if j not in matched_new:
            changed.append({"image":image,"action":"ADD_BBOX","before_xyxy":"",
                            "after_xyxy":str(box),"reason":"Human added missing detection"})
    return changed


def archive_detection_review():
    """Preserve the earlier human decisions and edited labels before another review.

    Do not alter model proposals or extracted frames. Review downstream outputs must
    be rebuilt from the new annotations if they already exist.
    """
    downstream = [WORK / "crop_manifest.csv", WORK / "classification_review.csv"]
    present = [str(p) for p in downstream if p.exists()]
    if present:
        raise RuntimeError(
            "Cannot redo detection review while downstream crop/class review exists: "
            + ", ".join(present)
            + ". Archive and rebuild downstream work before retrying."
        )
    sources = [WORK / "detection_review.csv", WORK / "bbox_changes.csv",
               WORK / "reviewed_labels", WORK / "reviewed_previews"]
    sources = [p for p in sources if p.exists()]
    if not sources:
        print("No previous detection review found; starting fresh.")
        return
    archive = ensure(WORK / "review_history" /
                     ("review_det_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    for source in sources:
        shutil.move(str(source), str(archive / source.name))
    print(f"Previous detection-review files archived to: {archive}")


def backup_saved_review():
    """Copy (not move) human-reviewed labels and decisions before reopening them."""
    downstream = [WORK / "crop_manifest.csv", WORK / "classification_review.csv"]
    present = [str(p) for p in downstream if p.exists()]
    if present:
        raise RuntimeError(
            "Cannot edit Detection boxes after crop/classification outputs exist: "
            + ", ".join(present)
            + ". Rebuild downstream outputs from revised boxes first."
        )
    sources = [WORK / "detection_review.csv", WORK / "bbox_changes.csv",
               WORK / "reviewed_labels", WORK / "reviewed_previews"]
    sources = [p for p in sources if p.exists()]
    if not sources:
        raise FileNotFoundError("No saved Detection review found to edit")
    dest = ensure(WORK / "review_history" /
                  ("before_edit_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    for source in sources:
        if source.is_dir():
            shutil.copytree(source, dest / source.name)
        else:
            shutil.copy2(source, dest / source.name)
    print(f"Saved review backup: {dest}")


def review_det(args):
    if getattr(args, "redo", False) and getattr(args, "edit_saved", False):
        raise ValueError("Use either --redo or --edit-saved, not both")
    if getattr(args, "image", "") and not getattr(args, "edit_saved", False):
        raise ValueError("--image requires --edit-saved")
    if getattr(args, "start_empty", False) and getattr(args, "edit_saved", False):
        raise ValueError("--start-empty cannot be combined with --edit-saved")

    if getattr(args, "redo", False):
        archive_detection_review()
    rows = read_csv(WORK / "frame_manifest.csv")
    active = [x for x in rows if x["image"]]
    history_path = WORK / "detection_review.csv"
    history = read_csv(history_path) if history_path.exists() else []
    bbox_changes_path = WORK / "bbox_changes.csv"
    bbox_changes = read_csv(bbox_changes_path) if bbox_changes_path.exists() else []
    done = {r["image"] for r in history}
    edit_saved = getattr(args, "edit_saved", False)
    target = getattr(args, "image", "")

    if edit_saved:
        active = [r for r in active if r["image"] in done]
        if target:
            active = [r for r in active if r["image"] == Path(target).name]
            if len(active) != 1:
                raise ValueError(f"Saved frame not found: {target}")
        if not active:
            raise RuntimeError("No saved Detection frames available for editing")
        backup_saved_review()

    ensure(WORK / "reviewed_labels")
    ensure(WORK / "reviewed_previews")
    window = "STEP12 Detection review"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        for row in active:
            file = row["image"]
            if not edit_saved and file in done:
                continue
            img = cv2.imread(str(WORK / "frames" / file))
            if img is None:
                raise ValueError(f"Missing frame: {file}")
            h, w = img.shape[:2]
            before = read_boxes(WORK / "pred_labels" / (Path(file).stem + ".txt"), w, h)
            saved_path = WORK / "reviewed_labels" / (Path(file).stem + ".txt")
            if edit_saved and not saved_path.is_file():
                raise FileNotFoundError(f"Saved bbox file missing: {saved_path}")
            # Re-open the actual human-saved boxes, NOT the old YOLO predictions.
            initial = read_boxes(saved_path, w, h) if edit_saved else (
                [] if getattr(args, "start_empty", False) else before)
            editor = BoxEditor(img, initial)
            cv2.setMouseCallback(window, editor.handle_mouse)
            while True:
                editor.display(window)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("u") and editor.history:
                    editor.boxes = editor.history.pop()
                elif key == ord("r"):
                    editor.history.append(editor.boxes.copy())
                    editor.boxes = editor.original.copy()
                elif key in (ord("s"), ord("x")):
                    status = "ACCEPTED" if key == ord("s") else "SKIPPED"
                    verified = editor.boxes if status == "ACCEPTED" else []
                    nboxes = write_boxes(saved_path, verified, w, h)
                    cv2.imwrite(str(WORK / "reviewed_previews" / file),
                                img if status == "SKIPPED" else annotate(img, verified))
                    record = {"image": file, "video_id": row["video_id"],
                              "review_status": status, "predicted_boxes": len(before),
                              "reviewed_boxes": nboxes,
                              "note": "Re-reviewed saved human annotation" if edit_saved else
                                      "Manual visual review; edit evidence in reviewed_previews"}
                    if edit_saved:
                        # Replace previous result, keeping one final decision per image.
                        history = [r for r in history if r["image"] != file]
                        bbox_changes = [r for r in bbox_changes if r["image"] != file]
                    history.append(record)
                    write_csv(history_path, history,
                              ["image", "video_id", "review_status", "predicted_boxes", "reviewed_boxes", "note"])
                    bbox_changes.extend(bbox_change_records(file, before, verified))
                    write_csv(bbox_changes_path, bbox_changes,
                              ["image", "action", "before_xyxy", "after_xyxy", "reason"])
                    print(f"{file}: {status} {len(initial)} -> {nboxes} (YOLO originally {len(before)})")
                    break
                elif key in (ord("q"), 27):
                    print(f"Review paused; {len(history)} saved decisions. Run command again to resume.")
                    return
    finally:
        cv2.destroyAllWindows()
    save_contact(REPORT / "figures/03_reviewed_bboxes.png",
                 sorted((WORK / "reviewed_previews").glob("*.jpg")))
    save_json(REPORT / "03_review_summary.json",
              {"frames_reviewed": len(history),
               "accepted": sum(r["review_status"] == "ACCEPTED" for r in history),
               "skipped": sum(r["review_status"] == "SKIPPED" for r in history)})
    log_event("review-det-edit" if edit_saved else "review-det",
              {"frames_reviewed": len(history), "edit_saved": edit_saved})
    print("REVIEW-DETECTION COMPLETE. Now run crop-classify")


def annotate(image,boxes):
    result=image.copy()
    for a,b,c,d in boxes:
        cv2.rectangle(result,(a,b),(c,d),(30,230,30),3)
    return result


def square_crop(im: Image.Image, xyxy, scale=1.20, size=1080):
    # Same policy as B9: bbox +20% context, square, pad if image boundary crossed.
    x1,y1,x2,y2 = xyxy
    side = max(x2-x1,y2-y1) * scale
    side = max(2,round(side))
    cx=(x1+x2)/2; cy=(y1+y2)/2
    left=round(cx-side/2); top=round(cy-side/2)
    right=left+side; bottom=top+side
    canvas=Image.new("RGB",(side,side),(114,114,114))
    area=(max(left,0),max(top,0),min(right,im.width),min(bottom,im.height))
    if area[2]<=area[0] or area[3]<=area[1]:
        raise ValueError("Crop outside image")
    piece=im.crop(area)
    canvas.paste(piece,(area[0]-left,area[1]-top))
    return canvas.resize((size,size), Image.Resampling.LANCZOS)


def load_resnet101(path: Path, class_order: list[str], device: str):
    import torch
    import torchvision.models as models
    if not path.is_file():
        raise FileNotFoundError(f"Classifier weights missing: {path}")
    try:
        ckpt=torch.load(path,map_location="cpu",weights_only=True)
    except Exception as exc:
        raise RuntimeError("Cannot load ResNet101 checkpoint safely. Check the training checkpoint format.") from exc
    if isinstance(ckpt,dict) and "class_to_idx" in ckpt:
        actual = ckpt["class_to_idx"]
        expected = {v:i for i,v in enumerate(class_order)}
        if actual != expected:
            raise ValueError(f"Class mapping mismatch! checkpoint={actual}; CLI={expected}")
    state = ckpt.get("model_state_dict",ckpt.get("state_dict",ckpt)) if isinstance(ckpt,dict) else ckpt
    if not isinstance(state,dict):
        raise ValueError("Not a state_dict or expected checkpoint; inspect the training code.")
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]:v for k,v in state.items()}
    model=models.resnet101(weights=None)
    model.fc=torch.nn.Linear(model.fc.in_features,3)
    model.load_state_dict(state,strict=True)
    model=model.to(device).eval()
    return model


def crop_classify(args):
    frames = read_csv(WORK / "frame_manifest.csv")
    frames = [r for r in frames if r["image"]]
    det_review = read_csv(WORK / "detection_review.csv")
    review_by_image = {r["image"]:r for r in det_review}
    missing = [r["image"] for r in frames if r["image"] not in review_by_image]
    if missing:
        raise RuntimeError(f"{len(missing)} frames not manually reviewed! First: {missing[0]}")
    if (WORK / "crop_manifest.csv").exists():
        raise FileExistsError("Crop manifest already exists; do not overwrite reviewed work.")
    order = [v.strip() for v in args.class_order.split(",")]
    if sorted(order) != sorted(CLASSES):
        raise ValueError(f"Invalid class order: {order}")
    model = None
    if args.cls_weights:
        model=load_resnet101(Path(args.cls_weights), order,args.device)
        import torch
        from torchvision import transforms
        preprocess=transforms.Compose([transforms.Resize((args.model_size,args.model_size)),
            transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    else:
        print("WARNING: no classifier weights; all class predictions are UNPREDICTED and must be manually labeled")
    crops_dir=ensure(WORK / "crops_pending")
    rows=[]
    for r in frames:
        file=r["image"]
        if review_by_image[file]["review_status"] != "ACCEPTED":
            continue
        with Image.open(WORK / "frames" / file) as frame:
            frame=frame.convert("RGB"); w,h=frame.size
            boxes=read_boxes(WORK / "reviewed_labels" / (Path(file).stem+".txt"),w,h)
            for idx,box in enumerate(boxes,1):
                crop=square_crop(frame,box,args.crop_scale,args.crop_size)
                name=f"{Path(file).stem}_object_{idx:03d}.jpg"
                crop.save(crops_dir/name,quality=94)
                pred="UNPREDICTED"; confidence=""
                if model is not None:
                    tensor=preprocess(crop).unsqueeze(0).to(args.device)
                    with torch.inference_mode():
                        probs=torch.softmax(model(tensor)[0],dim=0)
                    best=int(probs.argmax().item()); pred=order[best]
                    confidence=round(float(probs[best]),5)
                rows.append({"crop":name,"frame":file,"video_id":r["video_id"],
                    "box_index":idx,"x1":box[0],"y1":box[1],"x2":box[2],"y2":box[3],
                    "predicted_class":pred,"confidence":confidence,"model_name":str(args.cls_weights or "NONE")})
    write_csv(WORK / "crop_manifest.csv",rows,
        ["crop","frame","video_id","box_index","x1","y1","x2","y2","predicted_class","confidence","model_name"])
    save_contact(REPORT / "figures/04_crop_examples.png", sorted(crops_dir.glob("*.jpg")))
    save_json(REPORT / "04_crop_summary.json",{"crops":len(rows),"method":"Square crop with padding then 1080x1080 LANCZOS",
       "expansion_factor":args.crop_scale,"model":str(args.cls_weights or "NONE"),
       "class_order":order,"model_preprocess":"RGB resize then ImageNet mean/std - VERIFY against training config",
       "warning":"Classification model predictions are not accepted labels until review-cls."})
    log_event("crop-classify",{"crops":len(rows)})
    print(f"CROP-CLASSIFY PASSED: {len(rows)} crops. Next run review-cls")


def review_cls(args):
    rows=read_csv(WORK / "crop_manifest.csv")
    path=WORK / "classification_review.csv"
    history=read_csv(path) if path.exists() else []
    done={x["crop"] for x in history}
    ensure(WORK / "cls_review_removed")
    win="STEP12 Classification review"
    cv2.namedWindow(win,cv2.WINDOW_NORMAL)
    try:
        for row in rows:
            if row["crop"] in done:
                continue
            im=cv2.imread(str(WORK / "crops_pending" / row["crop"]))
            if im is None:
                raise ValueError(f"Missing crop: {row['crop']}")
            im=cv2.resize(im,(680,680))
            img=np.zeros((780,900,3),dtype=np.uint8)
            img[:680,:680]=im
            cv2.putText(img,"1=flower 2=mature 3=young S=confirm AI Q=quit",(8,706),
                cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),2)
            cv2.putText(img,"B=blur C=bad crop W=wrong object U=unrecognizable X=unspecified",(8,729),
                cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
            cv2.putText(img,("Suggested: " + row["predicted_class"] + "  p=" + str(row["confidence"]))[:85],
                (8,758),cv2.FONT_HERSHEY_SIMPLEX,.55,(200,230,240),2)
            cv2.imshow(win,img)
            while True:
                key=cv2.waitKey(0)&0xFF
                if key in (ord("1"),ord("2"),ord("3"),ord("x"),ord("s"),ord("b"),ord("c"),ord("w"),ord("u")):
                    if key in (ord("x"),ord("b"),ord("c"),ord("w"),ord("u")):
                        final=""
                        action={ord("x"):"REMOVE_UNSPECIFIED",ord("b"):"REMOVE_BLUR",
                                ord("c"):"REMOVE_BAD_CROP",ord("w"):"REMOVE_WRONG_OBJECT",
                                ord("u"):"REMOVE_UNRECOGNIZABLE"}[key]
                        shutil.copy2(WORK / "crops_pending" / row["crop"], WORK / "cls_review_removed" / row["crop"])
                    elif key==ord("s"):
                        if row["predicted_class"] not in CLASSES:
                            print("Cannot accept unknown prediction; press 1, 2, or 3")
                            continue
                        final=row["predicted_class"]; action="CONFIRM_AI_LABEL"
                    else:
                        final={ord("1"):"coconut_flower",ord("2"):"mature_coconut",ord("3"):"young_coconut"}[key]
                        action="HUMAN_ASSIGNED_CLASS"
                    history.append({"crop":row["crop"],"video_id":row["video_id"],
                       "predicted_class":row["predicted_class"],"confidence":row["confidence"],
                       "decision":action,"final_class":final,
                       "note":"Manual review (edit this note with a specific reason if discarded)"})
                    write_csv(path,history,["crop","video_id","predicted_class","confidence","decision","final_class","note"])
                    break
                elif key in (ord("q"),27):
                    print(f"Classification review paused: {len(history)}/{len(rows)}. Resume by rerunning.")
                    return
    finally:
        cv2.destroyAllWindows()
    save_contact(REPORT/"figures/05_removed_crop_examples.png",sorted((WORK/"cls_review_removed").glob("*.jpg")))
    counts=Counter(x["final_class"] or "REMOVED" for x in history)
    save_json(REPORT / "05_classification_review_summary.json",{"reviewed":len(history),"classes":counts})
    save_bar(REPORT / "figures/05_review_class_counts.png", "Verified crop class counts",
        list(CLASSES)+["REMOVED"], {"Count":[counts.get(x,0) for x in (*CLASSES,"REMOVED")]})
    log_event("review-cls",{"reviewed":len(history)})
    print(f"REVIEW CLASSIFICATION COMPLETE: {dict(counts)}. Fill video_assignments.csv and run finalize --dry-run")


def load_assignments():
    rows=read_csv(WORK / "video_assignments.csv")
    if not rows:
        raise RuntimeError("No video assignments")
    by_id={r["video_id"]:r for r in rows}
    if len(by_id)!=len(rows):
        raise ValueError("Duplicated video_id in video_assignments.csv")
    seen_groups={}
    for r in rows:
        split=r["split"].strip().lower()
        group=r["group_id"].strip()
        if split not in {"train","val","test"} or not group or group.startswith("FILL_ME"):
            raise ValueError(f"Fill real group_id (tree or flower source ID) and split for {r['video_id']}")
        if group in seen_groups and seen_groups[group]!=split:
            raise ValueError(f"DATA LEAKAGE: group {group} assigned to both {seen_groups[group]} and {split}")
        seen_groups[group]=split
        r["split"]=split
    return by_id


def read_dataset_counts(base: Path, kind):
    out={}
    for s in ("train","val","test"):
        if kind=="det":
            imgs=base/s/"images"
            lbs=base/s/"labels"
            if not imgs.is_dir() or not lbs.is_dir():
                raise FileNotFoundError(f"Missing YOLO split folders: {imgs} / {lbs}")
            image_n=sum(p.suffix.lower() in IMAGE_EXT for p in imgs.iterdir() if p.is_file())
            box_n=sum(len([x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()])
                      for p in lbs.glob("*.txt"))
            out[s]={"images":image_n,"boxes":box_n}
        else:
            out[s]={c:sum(p.suffix.lower() in IMAGE_EXT for p in (base/s/c).iterdir() if p.is_file()) for c in CLASSES}
    return out


def check_cross_split_near_duplicates(active, assignments, threshold=4):
    # Review flags; hashes alone are NOT proof of duplicate objects.
    baseline=[]
    for split in ("train","val","test"):
        for p in (OLD_DET/split/"images").iterdir():
            if p.suffix.lower() in IMAGE_EXT and p.is_file():
                baseline.append((split,str(p),p))
    all_entries=[]
    for split,filename,p in baseline:
        img=cv2.imread(str(p))
        if img is not None:
            all_entries.append((split,filename,image_hash(img)))
    flags=[]
    for r in active:
        split=assignments[r["video_id"]]["split"]
        img=cv2.imread(str(WORK / "frames" / r["image"]))
        if img is None:
            continue
        h=image_hash(img)
        for other_split,other_name,other_hash in all_entries:
            if split==other_split:
                continue
            d=hdist(h,other_hash)
            if d <= threshold:
                flags.append({"new_image":r["image"],"new_split":split,
                              "other_image":other_name,"other_split":other_split,
                              "phash_distance":d,"flag":"REVIEW_CROSS_SPLIT_SIMILARITY"})
        all_entries.append((split, r["image"],h))
    write_csv(REPORT / "cross_split_near_duplicates.csv",flags,
        ["new_image","new_split","other_image","other_split","phash_distance","flag"])
    # Do not erase user-entered judgments when rerunning finalize.
    decision_path=REPORT / "cross_split_review_decisions.csv"
    if flags and not decision_path.exists():
        template=[{"new_image":r["new_image"],"other_image":r["other_image"],
                   "decision":"PENDING","reason":""} for r in flags]
        write_csv(decision_path,template,["new_image","other_image","decision","reason"])
    return flags


def collect(args):
    a=load_assignments()
    frame_rows=[r for r in read_csv(WORK / "frame_manifest.csv") if r["image"]]
    dr=read_csv(WORK / "detection_review.csv")
    cr=read_csv(WORK / "crop_manifest.csv")
    cl=read_csv(WORK / "classification_review.csv")
    by_det={r["image"]:r for r in dr}
    by_cls={r["crop"]:r for r in cl}
    if len(by_det)!=len(dr) or len(by_cls)!=len(cl):
        raise ValueError("Duplicate review records: please reconcile CSV files")
    if any(r["image"] not in by_det for r in frame_rows):
        raise RuntimeError("Cannot export; some frames have not been reviewed")
    if any(r["crop"] not in by_cls for r in cr):
        raise RuntimeError("Cannot export; some crops have not been reviewed")
    if any(r["video_id"] not in a for r in frame_rows):
        raise RuntimeError("A video is not declared in assignments")
    accepted=[r for r in frame_rows if by_det[r["image"]]["review_status"]=="ACCEPTED"]
    accepted_names={r["image"] for r in accepted}
    # If a reviewer later excludes a frame to resolve a leakage flag, also exclude its crops.
    classes=[{**r, "final_class":by_cls[r["crop"]]["final_class"]} for r in cr
             if r["frame"] in accepted_names and by_cls[r["crop"]]["final_class"] in CLASSES]
    boxes_counter=Counter()
    for r in accepted:
        path=WORK/"reviewed_labels"/(Path(r["image"]).stem+".txt")
        boxes_counter[a[r["video_id"]]["split"]]+=sum(bool(s.strip()) for s in path.read_text(encoding="utf-8").splitlines())
    det_counter=Counter(a[r["video_id"]]["split"] for r in accepted)
    cls_counter=Counter((a[r["video_id"]]["split"],r["final_class"]) for r in classes)
    if sum(cls_counter.values()) > sum(boxes_counter.values()):
        raise AssertionError("More reviewed classification crops than accepted detection boxes")
    old_det=read_dataset_counts(OLD_DET,"det")
    old_cls=read_dataset_counts(OLD_CLS,"cls")
    details=[]
    for split in ("train","val","test"):
        details.append({"branch":"Detection","split":split,"class":"coconut_object",
           "images_before":old_det[split]["images"],"images_added":det_counter[split],
           "images_after":old_det[split]["images"]+det_counter[split],
           "boxes_before":old_det[split]["boxes"],"boxes_added":boxes_counter[split],
           "boxes_after":old_det[split]["boxes"]+boxes_counter[split]})
        for c in CLASSES:
            details.append({"branch":"Classification","split":split,"class":c,
               "images_before":old_cls[split][c],"images_added":cls_counter[(split,c)],
               "images_after":old_cls[split][c]+cls_counter[(split,c)],
               "boxes_before":"","boxes_added":"","boxes_after":""})
    write_csv(REPORT / "before_after.csv",details,
        ["branch","split","class","images_before","images_added","images_after","boxes_before","boxes_added","boxes_after"])
    flagged=check_cross_split_near_duplicates(accepted,a,args.phash_distance)
    summary={"source_videos":len(a),"accepted_detection_frames":len(accepted),
        "added_detection_boxes":sum(boxes_counter.values()),"added_classification_crops":len(classes),
        "cross_split_phash_review_flags":len(flagged),"no_new_augmentation":True,
        "provenance_warning":"User must confirm no new video/tree overlaps with OLD datasets. Filename/hash checks cannot prove independence.",
        "classification_model_predictions":"Only human-reviewed labels are exported."}
    save_json(REPORT / "06_final_summary.json",summary)
    save_bar(REPORT/"figures/06_detection_before_after.png", "Detection images before/after Step 12",
        ["train","val","test"],{"Before":[old_det[s]["images"] for s in ("train","val","test")],
        "After":[old_det[s]["images"]+det_counter[s] for s in ("train","val","test")]})
    save_bar(REPORT/"figures/06_classification_added_by_class.png", "Classification crops added by class",
        list(CLASSES),{"Train":[cls_counter[("train",c)] for c in CLASSES],
        "Val":[cls_counter[("val",c)] for c in CLASSES],"Test":[cls_counter[("test",c)] for c in CLASSES]})
    return a,accepted,classes,summary,details


def finalize(args):
    assignments,frames,crops,summary,details=collect(args)
    print("=== STEP12 REVIEWED SUPPLEMENT ===")
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    if args.dry_run:
        print(f"DRY-RUN: no datasets created; reports: {REPORT}")
        return
    if summary["cross_split_phash_review_flags"]:
        decisions_path=REPORT / "cross_split_review_decisions.csv"
        decisions=read_csv(decisions_path)
        reviewed={(r["new_image"],r["other_image"]):r for r in decisions}
        pending=[]
        for r in read_csv(REPORT / "cross_split_near_duplicates.csv"):
            decision=reviewed.get((r["new_image"],r["other_image"]),{})
            if decision.get("decision","").strip().upper() != "FALSE_POSITIVE" or not decision.get("reason","").strip():
                pending.append(r)
        if pending:
            raise RuntimeError(f"BLOCKED: {len(pending)} cross-split near-duplicate pairs require explicit FALSE_POSITIVE + reason in {decisions_path}. If they are genuine duplicates, revise assignments or exclude them and re-review first.")
    for p in (NEW_DET,NEW_CLS,SUP_DET,SUP_CLS):
        if p.exists():
            raise FileExistsError(f"Output exists (no overwrite): {p}")
    if NEW_DET.resolve()==OLD_DET.resolve() or NEW_CLS.resolve()==OLD_CLS.resolve():
        raise ValueError("Cannot overwrite original source datasets")
    # Baselines intact. .INCOMPLETE indicates interrupted export; do not train in that case.
    for p in (NEW_DET,NEW_CLS,SUP_DET,SUP_CLS):
        ensure(p)
        (p/".INCOMPLETE").write_text("Do not use until .COMPLETE exists",encoding="utf-8")
    for split in ("train","val","test"):
        ensure(SUP_DET/split/"images"); ensure(SUP_DET/split/"labels")
        for cls in CLASSES:
            ensure(SUP_CLS/split/cls)
    try:
        shutil.copytree(OLD_DET,NEW_DET,dirs_exist_ok=True)
        shutil.copytree(OLD_CLS,NEW_CLS,dirs_exist_ok=True)
        for r in frames:
            split=assignments[r["video_id"]]["split"]
            source=WORK/"frames"/r["image"]
            target=NEW_DET/split/"images"/r["image"]
            if target.exists():
                raise FileExistsError(f"Filename collision: {target}")
            shutil.copy2(source,target)
            shutil.copy2(source,SUP_DET/split/"images"/r["image"])
            label=WORK/"reviewed_labels"/(Path(r["image"]).stem+".txt")
            dest=NEW_DET/split/"labels"/label.name
            if dest.exists():
                raise FileExistsError(f"Label collision: {dest}")
            shutil.copy2(label,dest)
            shutil.copy2(label,SUP_DET/split/"labels"/label.name)
        for r in crops:
            split=assignments[r["video_id"]]["split"]
            target=NEW_CLS/split/r["final_class"]/r["crop"]
            if target.exists():
                raise FileExistsError(f"Crop collision: {target}")
            shutil.copy2(WORK/"crops_pending"/r["crop"],target)
            shutil.copy2(WORK/"crops_pending"/r["crop"],SUP_CLS/split/r["final_class"]/r["crop"])
        import yaml
        source_cfg=OLD_DET/"data.yaml"
        config=yaml.safe_load(source_cfg.read_text(encoding="utf-8")) if source_cfg.is_file() else {}
        config.update({"path":str(NEW_DET.resolve()),"train":"train/images",
                      "val":"val/images","test":"test/images","nc":1,"names":["coconut_object"]})
        (NEW_DET/"data.yaml").write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding="utf-8")
        sup_cfg={**config,"path":str(SUP_DET.resolve())}
        (SUP_DET/"data.yaml").write_text(yaml.safe_dump(sup_cfg,allow_unicode=True,sort_keys=False),encoding="utf-8")
        d=read_dataset_counts(NEW_DET,"det")
        c=read_dataset_counts(NEW_CLS,"cls")
        for split in ("train","val","test"):
            expect_det=next(x for x in details if x["branch"]=="Detection" and x["split"]==split)
            if d[split]["images"]!=expect_det["images_after"] or d[split]["boxes"]!=expect_det["boxes_after"]:
                raise RuntimeError(f"Output Detection verification failed in {split}")
            for cls in CLASSES:
                expected=next(x for x in details if x["branch"]=="Classification" and x["split"]==split and x["class"]==cls)
                if c[split][cls]!=expected["images_after"]:
                    raise RuntimeError(f"Output Classification verification failed: {split}/{cls}")
        # Independently verify supplement-only folders too.
        ds=read_dataset_counts(SUP_DET,"det")
        cs=read_dataset_counts(SUP_CLS,"cls")
        for split in ("train","val","test"):
            if ds[split]["images"]!=sum(assignments[r["video_id"]]["split"]==split for r in frames):
                raise RuntimeError(f"Supplement Detection frame count mismatch: {split}")
            for cls in CLASSES:
                if cs[split][cls]!=sum(assignments[r["video_id"]]["split"]==split and r["final_class"]==cls for r in crops):
                    raise RuntimeError(f"Supplement Classification crop count mismatch: {split}/{cls}")
        for p in (NEW_DET,NEW_CLS,SUP_DET,SUP_CLS):
            (p/".INCOMPLETE").unlink(missing_ok=True)
            (p/".COMPLETE").write_text("Step12 exported and counts verified\n",encoding="utf-8")
    except Exception:
        print("ERROR: datasets may be INCOMPLETE. Preserve report; remove incomplete folders before re-running.")
        raise
    save_json(REPORT/"07_export_validation.json",{"passed":True,"detection":str(NEW_DET),
        "classification":str(NEW_CLS),"supplement_detection":str(SUP_DET),
        "supplement_classification":str(SUP_CLS),"counts":details,"no_augmentation":True})
    log_event("finalize",summary)
    print(f"APPLY PASSED! DETECTION: {NEW_DET} | CLASSIFICATION: {NEW_CLS}")
    print(f"SUPPLEMENT ONLY: {SUP_DET} | {SUP_CLS}")
    print(f"All CSV/JSON/PNG in: {REPORT}")


def write_readme():
    ensure(REPORT)
    save_workflow_png(REPORT/"figures/00_step12_workflow.png")
    path=REPORT/"HOW_TO_REVIEW_STEP12.txt"
    if path.exists():
        return
    path.write_text("""STEP 12 - 4 VIDEO SUPPLEMENT (READ BEFORE APPLY)

SOURCE: data/data_bo_sung/*.mp4 (all 4 videos from the field)
NO AUGMENTATION. Existing B8 V3 / B11 V1 datasets are READ-ONLY.

1. prepare: sample video frames with configurable interval, flag blur, remove within-video near duplicates.
   Check frame_manifest.csv, figures/01_*.png. Blur flag is a REVIEW FLAG, not proof of error.
2. detect: YOLOv8s 1-class proposes boxes (possibly misses objects/false positives).
3. review-det: inspect EVERY frame: left-drag add bbox; right-click remove bbox;
   S saves verified boxes, X discards frame, U undo, R reset, Q pause/resume.
   Check pred/previews and detection_review.csv. If a frame has no objects, S can keep a negative image.
4. crop-classify: use verified YOLO boxes only, square crop with +20% context,
   border padding, 1080x1080 LANCZOS. Optional ResNet101 suggestion.
   Classification class map is coconut_flower, mature_coconut, young_coconut.
   Verify classifier mapping and training image normalization BEFORE trusting suggestions.
5. review-cls: EACH crop needs human-confirmed label. 1=flower, 2=mature,
   3=young, S=confirm AI suggestion, B=remove blur, C=bad crop,
   W=wrong object, U=unrecognizable, X=remove unspecified, Q=pause/resume.
6. Edit data/data_bo_sung/step12_work/video_assignments.csv:
   - group_id = tree/flower identity (not a fake default)
   - split = train/val/test. Related frames / same tree must share one split.
   - Video data that overlaps an older TRAIN tree MUST NOT go into VAL/TEST.
   - 4 new flowers from 1 tree are not 4 independent trees.
7. finalize --dry-run: reports before/after, pHash cross-split candidates, zero outputs.
   Review reports/cross_split_near_duplicates.csv. pHash flag is NOT a confirmed duplicate.
   If flags exist, fill reports/cross_split_review_decisions.csv with decision=FALSE_POSITIVE
   and a specific reason ONLY for genuinely different images. Genuine overlap must be
   resolved by excluding the new image or assigning the same split, not by false approval.
8. finalize --apply: copies both old datasets and adds confirmed data; no overwrites,
   no augmentation, checks before/after and saves .COMPLETE markers.

WARNING: Assessment on only four flowers/videos has low independent sample diversity.
Record provenance, camera conditions, parent tree IDs and any old dataset overlap.
Do not use same video or tree in training and evaluation across branches.

OUTPUT DATASETS:
 data/detection/processed/dataset_split_one_class_v4
 data/classification/processed/dataset_classification_augmented_v2
SUPPLEMENT-ONLY DATASETS:
 data/detection/processed/dataset_supplement_v1
 data/classification/processed/dataset_supplement_v1
REPORTS:
 reports/data_processing/12_video_supplement/ (CSV + JSON + PNG + event log)
""",encoding="utf-8")


def get_args():
    p=argparse.ArgumentParser(description="Step12: supplement 4 videos, no augmentation")
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare",help="Extract and deduplicate frames")
    a.add_argument("--videos",default=str(ROOT)); a.add_argument("--interval",type=float,default=3.0)
    a.add_argument("--near-dup-distance",type=int,default=4); a.add_argument("--blur-threshold",type=float,default=20.0)
    d=sub.add_parser("detect",help="Use YOLO 1-class to propose boxes")
    d.add_argument("--weights",default="models/detection/yolov8s_best.pt")
    d.add_argument("--conf",type=float,default=.25); d.add_argument("--iou",type=float,default=.5)
    d.add_argument("--imgsz",type=int,default=640); d.add_argument("--device",default="cpu")
    rd=sub.add_parser("review-det",help="Manually add/remove/approve YOLO bboxes")
    rd.add_argument("--redo",action="store_true",
                    help="Archive the previous detection review and review every frame again")
    rd.add_argument("--start-empty",action="store_true",
                    help="Start each frame with zero boxes; draw all verified objects by hand")
    rd.add_argument("--edit-saved",action="store_true",
                    help="Reopen the saved human-reviewed bboxes (backup automatically)")
    rd.add_argument("--image",default="",
                    help="With --edit-saved, edit only this exact saved frame filename")
    c=sub.add_parser("crop-classify",help="Crop approved boxes and optionally propose classes")
    c.add_argument("--cls-weights",default="",help="Optional path to 3-class ResNet101 state_dict")
    c.add_argument("--class-order",default="coconut_flower,mature_coconut,young_coconut")
    c.add_argument("--model-size",type=int,default=224)
    c.add_argument("--crop-size",type=int,default=1080); c.add_argument("--crop-scale",type=float,default=1.2)
    c.add_argument("--device",default="cpu")
    sub.add_parser("review-cls",help="Manually approve/relabel/reject each crop")
    f=sub.add_parser("finalize",help="Verify splits, stats, then make V4/V2 copies")
    mode=f.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run",action="store_true"); mode.add_argument("--apply",action="store_true")
    f.add_argument("--phash-distance",type=int,default=4)
    return p.parse_args()


def main():
    args=get_args()
    if args.command=="prepare" and args.interval<=0:
        raise ValueError("interval must be positive")
    write_readme()
    {"prepare":prepare,"detect":detect,"review-det":review_det,
     "crop-classify":crop_classify,"review-cls":review_cls,"finalize":finalize}[args.command](args)

if __name__=="__main__":
    main()
