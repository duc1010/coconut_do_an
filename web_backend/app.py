import csv
import shutil
import re
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select, func, delete
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from .db import DATA, ROOT, Job, Review, Session, init, run_dir
import psutil
import yaml
from . import model_profile as profiles
from .forecast import forecast

MAX_BYTES=int(os.environ.get("MAX_UPLOAD_MB","500"))*1024*1024
REQUESTS=Counter("coconut_http_requests_total","HTTP requests",["method","status"])
LATENCY=Histogram("coconut_http_request_seconds","HTTP response seconds")
JOBS=Gauge("coconut_jobs","Jobs by status",["status"])
CPU=Gauge("coconut_host_cpu_percent","Host CPU usage percent")
RAM=Gauge("coconut_host_ram_bytes","Host RAM used bytes")
WORKER_RSS=Gauge("coconut_worker_rss_bytes","Sampled worker process tree RSS bytes")
GPU_UTIL=Gauge("coconut_gpu_utilization_percent","Sampled GPU utilization",["gpu"])
GPU_MEM=Gauge("coconut_gpu_memory_used_bytes","Sampled GPU device memory used",["gpu"])

@asynccontextmanager
async def lifespan(app):
    init()
    yield

app=FastAPI(title="CoconutVision Local API",version="1.0",lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=os.environ.get("CORS_ORIGINS","http://localhost:5173,http://127.0.0.1:5173").split(","),allow_methods=["GET","POST","DELETE"],allow_headers=["*"])

@app.middleware("http")
async def measure(request,call_next):
    t=time.perf_counter()
    response=await call_next(request)
    REQUESTS.labels(request.method,str(response.status_code)).inc()
    LATENCY.observe(time.perf_counter()-t)
    return response

def job_dict(j):
    return {**{k:getattr(j,k) for k in ("id","filename","status","stage","created_at","started_at","finished_at","bunch_context","confidence","error")}, "model":profiles.metadata(j.id)}

def get_job(jid,completed=False):
    with Session() as s:
        j=s.get(Job,jid)
        if not j: raise HTTPException(404,"Job not found")
        if completed and j.status!="completed": raise HTTPException(409,"Analysis not completed")
        return job_dict(j)

def read_json(p):
    if not p.is_file(): raise HTTPException(404,"Result missing")
    return json.loads(p.read_text(encoding="utf-8"))
def read_csv(p):
    if not p.is_file(): raise HTTPException(404,"Result missing")
    with p.open(newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))

@app.get("/health")
def health():
    with Session() as s: s.execute(select(func.count()).select_from(Job)).scalar()
    try:
        worker=json.loads((DATA/"worker_metrics.json").read_text(encoding="utf-8"))
        online=time.time()-worker["sample_time"]<15
    except (OSError,ValueError,KeyError):online=False
    return {"status":"ok","database":"connected","mode":"local","worker_online":online}

@app.get("/metrics")
def metrics():
    with Session() as s:
        for status in ("queued","running","completed","failed"):
            JOBS.labels(status).set(s.scalar(select(func.count()).select_from(Job).where(Job.status==status)))
    CPU.set(psutil.cpu_percent())
    RAM.set(psutil.virtual_memory().used)
    GPU_UTIL.clear();GPU_MEM.clear()
    WORKER_RSS.set(float("nan"))
    try:
        sample=json.loads((DATA/"worker_metrics.json").read_text(encoding="utf-8"))
        if time.time()-sample["sample_time"]<15:
            WORKER_RSS.set(sample["worker_rss_bytes"])
            for g in sample["gpus"]:
                GPU_UTIL.labels(g["index"]).set(g["utilization_percent"])
                GPU_MEM.labels(g["index"]).set(g["memory_used_bytes"])
    except (OSError,ValueError,KeyError):pass
    return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)

@app.get("/api/model-profile")
def model_profile():
    try:
        p=profiles.load_profile()
        return {"profile":p,"profile_sha256":profiles.digest(p)}
    except (OSError,ValueError,yaml.YAMLError) as exc:
        raise HTTPException(503,"Invalid model profile; check configs/pipeline/web_model.yaml") from exc

@app.post("/api/jobs",status_code=202)
async def create_job(file:UploadFile=File(...),confidence:float|None=Form(None,ge=.01,le=.99),bunch_context:bool|None=Form(None),profile_sha256:str|None=Form(None),target_scope:str|None=Form(None)):
    # V3 is a video pipeline. Do not fabricate image-only tracking results.
    filename=Path((file.filename or "").replace("\\","/")).name
    if Path(filename).suffix.lower()!=".mp4": raise HTTPException(415,"MP4 required")
    current=model_profile()
    if profile_sha256 is not None and profile_sha256!=current["profile_sha256"]:
        raise HTTPException(409,"Model configuration changed; reload the page before submitting")
    frozen=profiles.snapshot(current["profile"],confidence,bunch_context)
    if frozen["profile"]["pipeline"]["version"]=="V4":
        from .target_scope import validate_scope,full_frame_scope
        try:
            if target_scope is not None and len(target_scope)>20000:raise ValueError("Target scope too large")
            scope=validate_scope(json.loads(target_scope)) if target_scope is not None else full_frame_scope()
        except (ValueError,TypeError) as exc:
            raise HTTPException(422,str(exc)) from exc
        frozen["target_scope_mode"]="manual_keyframes" if target_scope is not None else "automatic_full_frame"
        frozen["target_scope"]=scope
        frozen["target_scope_sha256"]=profiles.digest(scope)
    confidence=frozen["profile"]["detection"]["confidence"]
    bunch_context=frozen["profile"]["bunch_context"]["enabled"]
    jid="web_"+uuid.uuid4().hex
    folder=DATA/"uploads"/jid
    folder.mkdir(parents=True)
    dest=folder/"input.mp4"
    size=0
    try:
        with dest.open("wb") as f:
            while chunk:=await file.read(1024*1024):
                size+=len(chunk)
                if size>MAX_BYTES: raise HTTPException(413,"Video exceeds upload limit")
                f.write(chunk)
        if size<12: raise HTTPException(422,"Empty or invalid MP4")
        with dest.open("rb") as f:
            if f.read(12)[4:8]!=b"ftyp": raise HTTPException(422,"Invalid MP4 container header")
        profiles.write_json_atomic(folder/"model_profile.json",frozen)
        with Session.begin() as s:
            j=Job(id=jid,filename=filename[:255],confidence=confidence,bunch_context=bunch_context)
            s.add(j);s.flush()
            return job_dict(j)
    except Exception:
        dest.unlink(missing_ok=True)
        (folder/"model_profile.json").unlink(missing_ok=True)
        (folder/"model_profile.json.tmp").unlink(missing_ok=True)
        folder.rmdir()
        raise
    finally:
        await file.close()

@app.get("/api/jobs")
def jobs(limit:int=Query(100,ge=1,le=500)):
    with Session() as s:
        return [job_dict(j) for j in s.scalars(select(Job).order_by(Job.created_at.desc()).limit(limit))]

def job_paths(jid):
    if not re.fullmatch(r"web_[a-f0-9]{32}",jid):raise HTTPException(400,"Invalid job ID")
    return DATA/"uploads"/jid,run_dir(jid)

def folder_bytes(folder):
    if not folder.is_dir() or folder.is_symlink():return 0
    total=0
    for root,dirs,files in os.walk(folder,followlinks=False):
        dirs[:]=[d for d in dirs if not (Path(root)/d).is_symlink()]
        for name in files:
            p=Path(root)/name
            try:
                if not p.is_symlink():total+=p.stat().st_size
            except OSError:pass
    return total

@app.get("/api/storage")
def storage():
    with Session() as s:
        ids=list(s.scalars(select(Job.id)))
    rows=[]
    for jid in ids:
        if re.fullmatch(r"web_[a-f0-9]{32}",jid):
            paths=job_paths(jid)
            rows.append({"id":jid,"bytes":sum(folder_bytes(p) for p in paths)})
    return {"jobs":rows,"total_bytes":sum(r["bytes"] for r in rows),"scope":"Registered job input/output folders only"}

@app.delete("/api/jobs/{jid}")
def delete_job(jid:str,confirm:bool=Query(False)):
    if not confirm:raise HTTPException(400,"Explicit confirmation required")
    paths=job_paths(jid)
    # Move only the selected job's directories out of active paths, then
    # commit database removal. Retain renamed directories if cleanup fails.
    moved=[]
    try:
        with Session.begin() as s:
            j=s.get(Job,jid)
            if not j:raise HTTPException(404,"Job not found")
            if j.status not in ("completed","failed"):raise HTTPException(409,"Cannot delete an active job")
            for p in paths:
                if p.is_symlink() or not p.resolve().is_relative_to(p.parent.resolve()):
                    raise HTTPException(409,"Unsafe storage path")
                if p.exists():
                    trash=p.with_name(".deleted_"+p.name+"_"+uuid.uuid4().hex)
                    p.rename(trash);moved.append((p,trash))
            s.execute(delete(Review).where(Review.job_id==jid))
            s.delete(j)
    except Exception:
        for p,trash in reversed(moved):
            if trash.exists() and not p.exists():trash.rename(p)
        raise
    leftovers=[]
    for p,trash in moved:
        try:shutil.rmtree(trash)
        except OSError:leftovers.append(trash.name)
    return {"deleted":True,"cleanup_pending":leftovers}

@app.get("/api/jobs/{jid}")
def job(jid:str):
    return get_job(jid)

@app.get("/api/jobs/{jid}/results")
def results(jid:str):
    get_job(jid,True)
    root=run_dir(jid)
    final=root/"final_results"
    gallery=read_csv(final/"global_id_images"/"global_id_image_index.csv")
    frames=read_csv(final/"frame_results.csv")
    for g in gallery:
        gid=g["global_id"]
        member_dir=final/"global_id_images"/"members"/gid
        g["members"]=[{"name":p.stem,"url":f"/api/jobs/{jid}/files/final_results/global_id_images/members/{gid}/{p.name}"} for p in sorted(member_dir.glob("*.jpg"))] if re.fullmatch(r"G[0-9]+",gid) else []
        if g["representative_image"]:
            g["image_url"]=f"/api/jobs/{jid}/files/final_results/global_id_images/{g['representative_image']}"
    summary=read_json(final/"yield_summary.json")
    forecast_path=final/"harvest_forecast.json"
    outlook=read_json(forecast_path) if forecast_path.is_file() else forecast(summary,origin="retrospective_display")
    video_status=final/"browser_video_status.json"
    resources=DATA/"uploads"/jid/"resource_summary.json"
    return {"model":profiles.metadata(jid),"resources":read_json(resources) if resources.is_file() else {}, "summary":summary,"forecast":outlook,"video_status":read_json(video_status) if video_status.is_file() else {"status":"unknown"},"processing":read_json(final/"v3_processing_summary.json"),
            "objects":gallery,"frames":frames,
            "video_url":f"/api/jobs/{jid}/files/final_results/"+("browser_result.mp4" if (final/"browser_result.mp4").is_file() else "result_global_reid.mp4"),
            "browser_encoded":(final/"browser_result.mp4").is_file(),
            "csv_url":f"/api/jobs/{jid}/files/final_results/yield_summary.csv",
            "gallery_url":f"/api/jobs/{jid}/files/final_results/global_id_images/ALL_GLOBAL_IDS.html"}

@app.get("/api/jobs/{jid}/files/{relative:path}")
def files(jid:str,relative:str):
    get_job(jid,True)
    root=run_dir(jid).resolve()
    p=(root/relative).resolve()
    if not p.is_relative_to(root) or not p.is_file() or p.suffix.lower() not in {".jpg",".png",".mp4",".csv",".json",".html"}:
        raise HTTPException(404,"Artifact not found")
    # HTML is generated internally; never serve arbitrary uploaded HTML.
    return FileResponse(p)

class Feedback(BaseModel):
    vote:Literal["correct","incorrect"]|None=None
    rating:int|None=Field(None,ge=1,le=5)
    comment:str=Field("",max_length=1000)
    @model_validator(mode="after")
    def check(self):
        if self.vote is None and self.rating is None: raise ValueError("Vote or rating required")
        return self
class Box(BaseModel):
    x:float=Field(ge=0,le=1)
    y:float=Field(ge=0,le=1)
    width:float=Field(gt=0,le=1)
    height:float=Field(gt=0,le=1)
    label:Literal["coconut_flower","mature_coconut","young_coconut","coconut_object"]
    global_id:str|None=Field(None,max_length=40)
    @model_validator(mode="after")
    def bounds(self):
        if self.x+self.width>1.000001 or self.y+self.height>1.000001: raise ValueError("Box outside frame")
        return self
class Annotation(BaseModel):
    frame:int=Field(ge=1)
    boxes:list[Box]=Field(max_length=1000)

def save_review(jid,kind,payload):
    if jid: get_job(jid,True)
    with Session.begin() as s:
        r=Review(job_id=jid,kind=kind,payload=json.dumps(payload))
        s.add(r);s.flush()
        return {"id":r.id,"created_at":r.created_at}

@app.post("/api/jobs/{jid}/feedback")
def feedback(jid:str,body:Feedback):
    return save_review(jid,"prediction",body.model_dump())
@app.post("/api/feedback")
def application_feedback(body:Feedback):
    return save_review(None,"application",body.model_dump())
@app.get("/api/feedback")
def reviews():
    with Session() as s:
        return [{"id":r.id,"job_id":r.job_id,"kind":r.kind,"created_at":r.created_at,**json.loads(r.payload)}
                for r in s.scalars(select(Review).where(Review.kind!="annotation").order_by(Review.id.desc()).limit(500))]
@app.get("/api/jobs/{jid}/annotations/{frame}")
def annotations(jid:str,frame:int):
    get_job(jid,True)
    root=run_dir(jid)
    meta=read_json(root/"video_metadata.json")
    if frame<1 or frame>meta["decoded_frames"]: raise HTTPException(404,"Frame not found")
    with Session() as s:
        for r in s.scalars(select(Review).where(Review.job_id==jid,Review.kind=="annotation").order_by(Review.id.desc())):
            data=json.loads(r.payload)
            if data["frame"]==frame: return {**data,"source":"human"}
    rows=read_csv(root/"final_results"/"frame_objects.csv")
    w,h=meta["width"],meta["height"]
    boxes=[dict(x=float(r["x1"])/w,y=float(r["y1"])/h,width=(float(r["x2"])-float(r["x1"]))/w,
                height=(float(r["y2"])-float(r["y1"]))/h,label=r["final_class"] if r["final_class"] in ("coconut_flower","young_coconut","mature_coconut") else "coconut_object",
                global_id=r["global_id"] or None) for r in rows if int(r["frame"])==frame and r["overlay_type"]=="OBSERVED"]
    return {"frame":frame,"boxes":boxes,"source":"prediction"}
@app.post("/api/jobs/{jid}/annotations")
def save_annotation(jid:str,body:Annotation):
    get_job(jid,True)
    meta=read_json(run_dir(jid)/"video_metadata.json")
    if body.frame>meta["decoded_frames"]: raise HTTPException(404,"Frame not found")
    return save_review(jid,"annotation",body.model_dump())
