"""Run paired offline FP32/FP16 YOLO experiments. No training or Web jobs."""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from datetime import datetime,timezone
from statistics import mean
import psutil

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from web_backend.model_profile import load_profile, worker_arguments, fingerprint, digest, snapshot, write_json_atomic
from web_backend.resources import sample

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",nargs="+",required=True)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--out",default="outputs/benchmark/precision")
    p.add_argument("--compact",action="store_true",help="After each successful new benchmark run, keep CSV/JSON/logs and remove only its generated image/video files")
    p.add_argument("--ground-truth",help="CSV: video,mature,young,flower (unique visible IDs; video basename)")
    a=p.parse_args()
    if a.repeats<1:p.error("repeats must be positive")
    videos=[Path(x).resolve() for x in a.video]
    if any(not x.is_file() or x.suffix.lower()!=".mp4" for x in videos):p.error("Existing MP4 required")
    if len({x.name for x in videos})!=len(videos):p.error("Video basenames must be unique")
    import torch
    if not torch.cuda.is_available():p.error("CUDA required for paired comparison")
    profile=load_profile()
    identity=fingerprint(profile)
    tag=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out=Path(a.out).resolve()/tag;out.mkdir(parents=True)
    gt={}
    if a.ground_truth:
        with open(a.ground_truth,encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                if r["video"] in gt:raise ValueError("Duplicate GT video")
                counts=[int(r[k]) for k in ("mature","young","flower")]
                if min(counts)<0:raise ValueError("Negative GT count")
                gt[r["video"]]=counts
        if any(x.name not in gt for x in videos):p.error("GT missing video")
    meta=dict(profile=profile,profile_sha256=digest(profile),fingerprints=identity,
              cpu=platform.processor(),platform=platform.platform(),ram_bytes=psutil.virtual_memory().total,
              gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
              repeats=a.repeats,videos=[{"name":x.name,"sha256":sha(x)} for x in videos],
              note="YOLO only: FP32 versus FP16. Classifier and DeepSORT unchanged; full pipeline wall time and sampled device-wide VRAM. No warmup discarded; order alternates. Run exclusively on GPU.")
    (out/"environment.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    rows=[]
    for vi,video in enumerate(videos):
        for rep in range(a.repeats):
            for precision in (("fp32","fp16") if rep%2==0 else ("fp16","fp32")):
                jid=f"bench_{tag}_{vi}_{rep}_{precision}"
                with tempfile.TemporaryDirectory() as tmp:
                    write_json_atomic(Path(tmp)/"model_profile.json",snapshot(profile,origin="precision_benchmark"))
                    args=worker_arguments(profile,Path(tmp),jid,"cuda")
                    args[args.index("--video")+1]=str(video)
                    cmd=[sys.executable,"-u","-m","scripts.pipeline.run_v3_offline",*args,"--det-precision",precision]
                    baseline=sample(os.getpid())
                    start=time.perf_counter();rss=[];vram=[];rc=None
                    with (out/(jid+".log")).open("w",encoding="utf-8") as log:
                        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                        try:
                            while proc.poll() is None:
                                r=sample(proc.pid);rss.append(r["worker_rss_bytes"])
                                if r["gpus"]:vram.append(max(g["memory_used_bytes"] for g in r["gpus"]))
                                time.sleep(.5)
                            rc=proc.wait()
                        finally:
                            if proc.poll() is None:proc.terminate();proc.wait()
                    elapsed=time.perf_counter()-start
                if rc:raise RuntimeError(f"{jid} failed; inspect {out}")
                if fingerprint(profile)!=identity:raise RuntimeError("Code or weights changed during comparison")
                final=ROOT/"outputs"/"pipeline_v3"/jid/"final_results"
                s=json.loads((final/"yield_summary.json").read_text(encoding="utf-8"))
                m=json.loads((final/"v3_processing_summary.json").read_text(encoding="utf-8"))
                t=m["stage_seconds"];n=m["decoded_frames"]
                counts=[s[k] for k in ("mature_coconut_unique","young_coconut_unique","coconut_flower_structures_unique")]
                row=dict(run=jid,video=video.name,repeat=rep+1,precision=precision,frames=n,
                    pipeline_seconds=t["total"],pipeline_fps=n/t["total"],wall_seconds=elapsed,
                    detection_tracking_seconds=t.get("detection_tracking"),classification_seconds=t.get("classification"),
                    peak_rss_bytes=max(rss,default=None),peak_device_vram_bytes=max(vram,default=None),
                    baseline_device_vram_bytes=max([g["memory_used_bytes"] for g in baseline["gpus"]],default=None),
                    mature=counts[0],young=counts[1],flower=counts[2],uncertain=s["uncertain_global_ids"],
                    count_mae=mean(abs(x-y) for x,y in zip(counts,gt[video.name])) if video.name in gt else None)
                rows.append(row)
                with (out/"runs.csv").open("w",newline="",encoding="utf-8") as f:
                    w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
                if a.compact:
                    # Only newly created bench output, never ordinary web jobs or source videos.
                    for f in final.parent.rglob('*'):
                        if f.is_file() and not f.is_symlink() and f.suffix.lower() in ('.jpg','.jpeg','.png','.mp4','.avi'):
                            f.unlink()
                print(row,flush=True)
    summary=[]
    for precision in ("fp32","fp16"):
        group=[r for r in rows if r["precision"]==precision]
        record={"precision":precision,"n":len(group)}
        for key in ("pipeline_seconds","pipeline_fps","wall_seconds","detection_tracking_seconds","peak_rss_bytes","peak_device_vram_bytes","count_mae"):
            vals=[r[key] for r in group if r[key] is not None]
            record[key+"_mean"]=mean(vals) if vals else None
        summary.append(record)
    with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print("Evidence:",out)
if __name__=="__main__":main()
