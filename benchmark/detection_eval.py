"""One-class detection precision/recall/F1 on independently labeled frames.

GT CSV: video,frame,x1,y1,x2,y2; pixels at original frame size, 1-based frame.
For an exhaustively labeled negative frame, leave all 4 coordinates blank.
Only explicitly labeled frames are scored; rejected-quality frames count as
zero predictions. This is F1 at configured detection confidence and IoU,
not mAP or a tracking/identity metric.
"""
import argparse,csv,json,math
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BOX=("x1","y1","x2","y2")

def box(row):
    b=tuple(float(row[k]) for k in BOX)
    if not all(math.isfinite(v) for v in b) or not (0<=b[0]<b[2] and 0<=b[1]<b[3]):
        raise ValueError("Invalid pixel box")
    return b

def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def match(gt,pred,threshold):
    remaining=list(gt);tp=fp=0
    for conf,b in sorted(pred,key=lambda x:-x[0]):
        if remaining:
            j=max(range(len(remaining)),key=lambda j:iou(b,remaining[j]))
            if iou(b,remaining[j])>=threshold:
                tp+=1;remaining.pop(j);continue
        fp+=1
    return tp,fp,len(remaining)

def metrics(tp,fp,fn):
    return dict(tp=tp,fp=fp,fn=fn,
        precision=tp/(tp+fp) if tp+fp else None,
        recall=tp/(tp+fn) if tp+fn else None,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",required=True,help="precision_compare runs.csv")
    p.add_argument("--gt",required=True)
    p.add_argument("--iou",type=float,default=.5)
    a=p.parse_args()
    if not 0<a.iou<=1:p.error("IoU must be in (0,1]")
    gt=defaultdict(dict)
    with open(a.gt,encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            frame=int(r["frame"])
            if frame<1:raise ValueError("Frame is 1-based")
            rows=gt[r["video"]].setdefault(frame,[])
            if all(not r[k].strip() for k in BOX):
                if rows:raise ValueError("Negative frame already contains a box")
                rows.append(None)
            else:
                if None in rows:raise ValueError("Positive box in negative frame")
                rows.append(box(r))
    if not gt:p.error("No labeled frames")
    with open(a.runs,encoding="utf-8-sig",newline="") as f:runs=list(csv.DictReader(f))
    if not runs:p.error("No completed runs")
    environment=json.loads(Path(a.runs).with_name('environment.json').read_text(encoding='utf-8'))
    confidence=float(environment['profile']['detection']['confidence'])
    output=[]
    for r in runs:
        if r["video"] not in gt:raise ValueError("Missing frame GT: "+r["video"])
        frames=gt[r["video"]]
        if max(frames)>int(r["frames"]):raise ValueError("GT frame outside video")
        pred=defaultdict(list)
        path=ROOT/"outputs"/"pipeline_v3"/r["run"]/"tracking"/"detections.csv"
        with path.open(encoding="utf-8-sig",newline="") as f:
            for d in csv.DictReader(f):
                n=int(d["frame"])
                if n in frames and float(d["confidence"])>=confidence:pred[n].append((float(d["confidence"]),box(d)))
        tp=fp=fn=0
        for n,boxes in frames.items():
            t,p_,f_=match([b for b in boxes if b is not None],pred[n],a.iou)
            tp+=t;fp+=p_;fn+=f_
        output.append(dict(run=r["run"],video=r["video"],precision_mode=r["precision"],labeled_frames=len(frames),iou=a.iou,confidence=confidence,**metrics(tp,fp,fn)))
    dest=Path(a.runs).with_name("detection_f1.csv")
    with dest.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    for mode in ("fp32","fp16"):
        rows=[r for r in output if r["precision_mode"]==mode]
        if rows:print(mode,json.dumps(metrics(*[sum(r[k] for r in rows) for k in ("tp","fp","fn")])))
    print(dest)
if __name__=="__main__":main()
