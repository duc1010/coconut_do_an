"""Optional overlay of reviewed Global IDs on original MP4, read-only inputs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[2]


def path(s):
    p=Path(s)
    return p if p.is_absolute() else ROOT / p


def csv_rows(p):
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description="Render local track -> Global ID annotations on original UAV MP4")
    p.add_argument("--video",required=True)
    p.add_argument("--tracks",required=True)
    p.add_argument("--mapping",required=True)
    p.add_argument("--inventory",required=True)
    p.add_argument("--output-video",required=True)
    p.add_argument("--max-frames",type=int,default=0)
    a=p.parse_args()
    vid,trackfile,mapfile,invfile,out=map(path,[a.video,a.tracks,a.mapping,a.inventory,a.output_video])
    for infile in (vid,trackfile,mapfile,invfile):
        if not infile.is_file(): raise FileNotFoundError(infile)
    if out.exists(): raise FileExistsError(out)
    mapping={int(x["local_track_id"]):x["global_id"] for x in csv_rows(mapfile)}
    inventory={x["global_id"]:x for x in csv_rows(invfile)}
    perframe=defaultdict(list)
    for r in csv_rows(trackfile):
        if r["predicted"].lower().strip()!="false" or int(r["missed_frames"])!=0: continue
        perframe[int(r["frame"])].append(r)
    cap=cv2.VideoCapture(str(vid))
    if not cap.isOpened(): raise RuntimeError(f"Cannot open {vid}")
    w,h=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    out.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    if not writer.isOpened():
        cap.release(); raise RuntimeError(f"Cannot make video {out}")
    count=0
    try:
        while a.max_frames==0 or count<a.max_frames:
            ok,frame=cap.read()
            if not ok: break
            frame_id=count+1  # run_deepsort.py CSV is 1-based
            for r in perframe.get(frame_id,[]):
                tid=int(r["track_id"])
                if tid not in mapping: continue
                gid=mapping[tid]
                info=inventory[gid]
                x1,y1,x2,y2=(int(float(r[k])) for k in ("x1","y1","x2","y2"))
                x1=max(0,min(x1,w-1));x2=max(0,min(x2,w-1));y1=max(0,min(y1,h-1));y2=max(0,min(y2,h-1))
                if x2<=x1 or y2<=y1: continue
                color=(0,195,0) if info["status"]=="CONFIRMED" else (0,155,255)
                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                label=f"{gid} {info['final_class']}"
                cv2.putText(frame,label,(x1,max(24,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
            cv2.putText(frame,f"Global Re-ID | frame {frame_id}",(20,36),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
            writer.write(frame)
            count+=1
    finally:
        cap.release();writer.release()
    print(f"VIDEO RENDERED: {out}; frames={count}")


if __name__=="__main__":
    main()
