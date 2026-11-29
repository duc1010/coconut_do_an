"""Collect real local Docker/Prometheus evidence, no changes to jobs or volumes."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]
COMPOSE=["docker","compose","-f","compose.yaml","-f","compose.gpu.yaml","-f","compose.lightweight.yaml"]
def fetch(url):
    with urlopen(url,timeout=8) as r:return r.read().decode("utf-8")
def capture_cmd(out,name,cmd):
    r=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=45)
    (out/name).write_text(r.stdout+"\n"+r.stderr,encoding="utf-8")
    return r.returncode
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds",type=int,default=90)
    p.add_argument("--interval",type=int,default=5)
    p.add_argument("--job",help="Optional completed web job ID")
    a=p.parse_args()
    if not 1<=a.seconds<=3600 or not 1<=a.interval<=60:p.error("Invalid duration/interval")
    out=ROOT/"outputs"/"benchmark"/("docker_evidence_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    for name,cmd in [("git_commit.txt",["git","rev-parse","HEAD"]),("compose_ps.txt",COMPOSE+["ps"]),("docker_stats.txt",["docker","stats","--no-stream"]),("gpu.txt",["nvidia-smi"]),("disk.txt",["docker","system","df"]),("worker_logs.txt",COMPOSE+["logs","--tail","100","worker"]),("backend_logs.txt",COMPOSE+["logs","--tail","100","backend"])]:
        try:capture_cmd(out,name,cmd)
        except (OSError,subprocess.SubprocessError) as exc:(out/name).write_text(str(exc),encoding="utf-8")
    for name,url in [("health.json","http://127.0.0.1:8000/health"),("profile.json","http://127.0.0.1:8000/api/model-profile"),("prometheus_targets.json","http://127.0.0.1:9090/api/v1/targets")]:
        try:(out/name).write_text(fetch(url),encoding="utf-8")
        except OSError as exc:(out/(name+".error")).write_text(str(exc),encoding="utf-8")
    deadline=time.monotonic()+a.seconds
    i=0
    while time.monotonic()<deadline:
        i+=1
        entry={"timestamp":datetime.now(timezone.utc).isoformat()}
        try:
            metrics=fetch("http://127.0.0.1:8000/metrics")
            (out/f"metrics_{i:04d}.prom").write_text(metrics,encoding="utf-8")
            entry["metrics_file"]=f"metrics_{i:04d}.prom"
        except OSError as exc:entry["error"]=str(exc)
        with (out/"samples.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(entry)+"\n")
        print("Monitoring sample",i,flush=True)
        time.sleep(min(a.interval,max(0,deadline-time.monotonic())))
    if a.job:
        import re
        if not re.fullmatch(r"web_[a-f0-9]{32}",a.job):p.error("Invalid job ID")
        for name in ("model_profile.json","model_execution.json","resource_summary.json","worker.log"):
            src=ROOT/"outputs"/"web"/"uploads"/a.job/name
            if src.is_file():(out/("job_"+name)).write_bytes(src.read_bytes())
    print("Evidence:",out)
if __name__=="__main__":main()
