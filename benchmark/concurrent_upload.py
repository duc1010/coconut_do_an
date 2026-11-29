"""Bounded local concurrent upload and serial GPU-queue integration test."""
import argparse,csv,json,time,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime,timezone
import requests

ROOT=Path(__file__).resolve().parents[1]
BASE="http://127.0.0.1:8000"
def get(path):
    r=requests.get(BASE+path,timeout=15);r.raise_for_status();return r.json()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",required=True)
    p.add_argument("--users",type=int,default=2,choices=[2,3])
    p.add_argument("--timeout",type=int,default=1200)
    a=p.parse_args()
    video=Path(a.video).resolve()
    if not video.is_file() or video.suffix.lower()!=".mp4" or video.stat().st_size>50*1024**2:p.error("Use a short real MP4 <=50 MiB")
    h=get("/health")
    if not h.get("worker_online"):p.error("Worker offline")
    if any(x["status"] in ("queued","running") for x in get("/api/jobs?limit=500")):p.error("Finish active jobs first")
    profile=get("/api/model-profile")
    out=ROOT/"outputs"/"benchmark"/("upload_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    with video.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    (out/"environment.json").write_text(json.dumps(dict(users=a.users,video=video.name,video_sha256=sha,profile=profile,health=h),indent=2),encoding="utf-8")
    def send(i):
        start=time.monotonic()
        row=dict(client=i,id="",http_status=None,upload_seconds=None,status="submit_error",error="")
        try:
            with video.open("rb") as f:
                r=requests.post(BASE+"/api/jobs",files={"file":(f"benchmark_{i}_{video.name}",f,"video/mp4")},data={"profile_sha256":profile["profile_sha256"],"bunch_context":"false"},timeout=90)
            row["http_status"]=r.status_code
            r.raise_for_status()
            j=r.json();row.update(id=j["id"],status=j["status"])
        except (requests.RequestException,ValueError,KeyError) as exc:row["error"]=str(exc)
        row["upload_seconds"]=time.monotonic()-start
        return row
    t=time.monotonic()
    with ThreadPoolExecutor(max_workers=a.users) as pool:rows=list(pool.map(send,range(1,a.users+1)))
    submit_seconds=time.monotonic()-t
    deadline=time.monotonic()+a.timeout
    while time.monotonic()<deadline:
        for r in rows:
            if r["id"] and r["status"] not in ("completed","failed"):
                try:
                    j=get("/api/jobs/"+r["id"])
                    r.update(status=j["status"],started_at=j.get("started_at"),finished_at=j.get("finished_at"),error=j.get("error") or "")
                except (requests.RequestException,ValueError,KeyError) as exc:r["error"]=str(exc)
        print([(r["client"],r["status"]) for r in rows],flush=True)
        if all(not r["id"] or r["status"] in ("completed","failed") for r in rows):break
        time.sleep(5)
    for r in rows:
        if r["id"] and r["status"] not in ("completed","failed"):r["status"]="timeout_pending"
    fields=["client","id","http_status","upload_seconds","status","started_at","finished_at","error"]
    with (out/"jobs.csv").open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    good=sum(r["http_status"]==202 for r in rows)
    summary=dict(users=a.users,accepted=good,submission_rps=a.users/submit_seconds,average_upload_seconds=sum(r["upload_seconds"] for r in rows)/len(rows),submission_failure_rate=(a.users-good)/a.users,completed=sum(r["status"]=="completed" for r in rows),failed=sum(r["status"]=="failed" for r in rows),pending=sum(r["status"]=="timeout_pending" for r in rows),note="Concurrent submissions; single worker serial inference. Jobs retained for inspection.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2));print(out)
    if summary["completed"]!=a.users:raise SystemExit(1)
if __name__=="__main__":main()
