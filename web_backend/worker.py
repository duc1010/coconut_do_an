"""Single GPU worker. Run separately from the API; no request blocks on inference."""
import os
import re
import subprocess
import sys
import time
from .resources import Monitor
from .forecast import save_forecast
from .video import encode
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
    if p["pipeline"]["version"]=="V4":
        execution.update(target_scope_mode=frozen.get("target_scope_mode","manual_keyframes"),target_scope_sha256=frozen["target_scope_sha256"])
    manifest=folder/"model_execution.json"
    profiles.write_json_atomic(manifest,execution)
    change(jid,stage="model_fingerprinting")
    execution.update(profiles.fingerprint(p),status="running")
    profiles.write_json_atomic(manifest,execution)
    cmd=[sys.executable,"-u","-m","scripts.pipeline.run_v3_offline",*profiles.worker_arguments(p,folder,jid,device)]
    with (folder/"worker.log").open("w",encoding="utf-8") as log:
        with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace") as proc:
            for line in proc.stdout:
                log.write(line);log.flush()
                m=re.match(r"=== ([a-z_]+) ===",line.strip())
                if m:change(jid,stage=m.group(1))
            if proc.wait()!=0:raise RuntimeError("Pipeline failed; see worker.log on deployment host")
    if profiles.fingerprint(p)!={k:execution[k] for k in ("detection","classification","pipeline_source_sha256")}:
        raise RuntimeError("Checkpoint or pipeline source changed during inference; result not accepted")
    if p["pipeline"]["version"]=="V4" and profiles.read_snapshot(jid).get("target_scope_sha256")!=execution["target_scope_sha256"]:
        raise RuntimeError("Target scope changed during inference")
    final=run_dir(jid)/"final_results"
    for name in ("yield_summary.json","global_inventory.csv","global_id_images/ALL_GLOBAL_IDS.html","result_global_reid.mp4"):
        if not (final/name).is_file():raise RuntimeError("Missing result: "+name)
    save_forecast(final)
    change(jid,stage="browser_encoding")
    encode_started=time.perf_counter()
    if p["pipeline"]["revision"] in ("v4-web-013","v4-web-014","v4-web-015","v4-web-016","v4-web-017","v4-web-018","v4-web-019","v4-web-020","v4-web-021","v4-web-022","v4-web-023","v4-web-024"):encode(final,fast=True)
    else:encode(final)
    execution.update(status="verified",finished_at=now(),browser_encode_seconds=round(time.perf_counter()-encode_started,3))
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
