"""Single GPU worker. Run separately from the API; no request blocks on inference."""
import os
import re
import shutil
import subprocess
import sys
import time
from .resources import Monitor
from . import model_profile as profiles
from sqlalchemy import select, update
from .db import DATA, ROOT, Job, Session, init, now, run_dir

def claim():
    with Session.begin() as s:
        j=s.scalar(select(Job).where(Job.status=="queued").order_by(Job.created_at).limit(1))
        if j is None:return None
        result=s.execute(update(Job).where(Job.id==j.id,Job.status=="queued").values(status="running",stage="starting",started_at=now()))
        return j.id if result.rowcount==1 else None

def change(jid,**kw):
    with Session.begin() as s:s.execute(update(Job).where(Job.id==jid).values(**kw))

def process(jid):
    with Session() as s:j=s.get(Job,jid)
    folder=DATA/"uploads"/jid
    frozen=profiles.read_snapshot(jid)
    if frozen is None:
        # Only pre-upgrade queued jobs lack a snapshot; record this explicitly.
        frozen=profiles.snapshot(profiles.load_profile(),j.confidence,j.bunch_context,origin="legacy_queue_execution")
        profiles.write_json_atomic(folder/"model_profile.json",frozen)
    p=frozen["profile"]
    device=os.environ.get("COCONUT_DEVICE","auto")
    execution=dict(status="fingerprinting",started_at=now(),requested_device=device,profile_sha256=frozen["profile_sha256"])
    manifest=folder/"model_execution.json"
    profiles.write_json_atomic(manifest,execution)
    change(jid,stage="model_fingerprinting")
    execution.update(profiles.fingerprint(p),status="running")
    profiles.write_json_atomic(manifest,execution)
    cmd=[sys.executable,"-u","-m","scripts.pipeline.run_v3_offline",*profiles.worker_arguments(p,folder,jid,device)]
    with (folder/"worker.log").open("w",encoding="utf-8") as log:
        with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace") as p:
            for line in p.stdout:
                log.write(line);log.flush()
                m=re.match(r"=== ([a-z_]+) ===",line.strip())
                if m:change(jid,stage=m.group(1))
            if p.wait()!=0:raise RuntimeError("Pipeline failed; see worker.log on deployment host")
    if profiles.fingerprint(p)!={k:execution[k] for k in ("detection","classification","pipeline_source_sha256")}:
        raise RuntimeError("Checkpoint or pipeline source changed during inference; result not accepted")
    final=run_dir(jid)/"final_results"
    for name in ("yield_summary.json","global_inventory.csv","global_id_images/ALL_GLOBAL_IDS.html","result_global_reid.mp4"):
        if not (final/name).is_file():raise RuntimeError("Missing result: "+name)
    ffmpeg=shutil.which("ffmpeg")
    if ffmpeg:
        change(jid,stage="browser_encoding")
        result=subprocess.run([ffmpeg,"-nostdin","-y","-i",str(final/"result_global_reid.mp4"),"-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(final/"browser_result.mp4")],capture_output=True)
        if result.returncode!=0:(final/"browser_result.mp4").unlink(missing_ok=True)
    execution.update(status="verified",finished_at=now())
    profiles.write_json_atomic(manifest,execution)
    change(jid,status="completed",stage="completed",finished_at=now())

def main():
    init()
    monitor=Monitor(os.getpid());monitor.thread.start()
    # One worker instance only: interrupted jobs are marked failed, not silently rerun.
    with Session.begin() as s:s.execute(update(Job).where(Job.status=="running").values(status="failed",stage="interrupted",error="Worker restarted",finished_at=now()))
    while True:
        jid=claim()
        if not jid:time.sleep(1);continue
        monitor.start_job(jid)
        try:process(jid)
        except Exception as e:
            manifest=DATA/"uploads"/jid/"model_execution.json"
            try:
                import json
                if manifest.is_file():
                    info=json.loads(manifest.read_text(encoding="utf-8"));info.update(status="failed",finished_at=now())
                    profiles.write_json_atomic(manifest,info)
            except (OSError,ValueError):pass
            change(jid,status="failed",stage="failed",error=str(e)[:500],finished_at=now())
            print(jid,e,flush=True)
        finally:
            try:monitor.finish_job(jid)
            except OSError as e:print("Resource summary:",e,flush=True)

if __name__=="__main__":main()
