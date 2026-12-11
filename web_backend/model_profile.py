"""Validated operator configuration and per-job provenance, without DB migration.

Profile is frozen at submission. Weights and code are fingerprinted on the worker,
where model files actually exist. Paths and architecture labels are operator
settings; hashes identify content, not model quality or training provenance.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .db import ROOT, DATA, run_dir, now

class Strict(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True,allow_inf_nan=False)
class Pipeline(Strict):
    version:Literal["V3","V4"]
    revision:str=Field(min_length=1,max_length=80)
class Detection(Strict):
    model:str=Field(pattern=r"^[A-Za-z0-9_.-]{1,80}$")
    weights:str
    image_size:int=Field(ge=64,le=4096,multiple_of=32)
    confidence:float=Field(ge=.01,le=.99)
    iou:float=Field(gt=0,le=1)
    batch:int=Field(ge=1,le=64)
class Classification(Strict):
    model:Literal["resnet101","mobilenet_v2"]
    weights:str
    image_size:int=Field(ge=64,le=2048)
    batch:int=Field(ge=1,le=64)
class Tracking(Strict):
    max_age:int=Field(ge=1)
    n_init:int=Field(ge=1)
    max_iou_distance:float=Field(ge=0,le=1)
    max_cosine_distance:float=Field(ge=0,le=1)
    nn_budget:int=Field(ge=1)
class Reid(Strict):
    similarity_threshold:float=Field(ge=0,le=1)
    min_crops:int=Field(ge=1)
    class_threshold:float=Field(ge=0,le=1)
class Context(Strict):
    enabled:bool
    context_weight:float=Field(ge=0,le=.5)
class Quality(Strict):
    enabled:bool
    min_blur:float=Field(ge=0)
    min_mean:float=Field(ge=0,le=255)
    max_mean:float=Field(ge=0,le=255)
    max_clipped:float=Field(ge=0,le=1)
class Crops(Strict):
    size:int=Field(ge=64,le=4096)
    max_per_track:int=Field(ge=1,le=64)
class Smoothing(Strict):
    strength:float=Field(ge=0,le=1)
    iou:float=Field(ge=0,le=1)
    interpolate_gap:int=Field(ge=0,le=30)
class Profile(Strict):
    pipeline:Pipeline
    detection:Detection
    classification:Classification
    tracking:Tracking
    reid:Reid
    bunch_context:Context
    quality:Quality
    crops:Crops
    smoothing:Smoothing
    @model_validator(mode="after")
    def validate_profile(self):
        for name,suffix in ((self.detection.weights,".pt"),(self.classification.weights,".pth")):
            p=Path(name)
            if p.is_absolute() or p.suffix.lower()!=suffix or p.parts[:1]!=("models",) or ".." in p.parts or "\\" in name or ":" in name:
                raise ValueError("Use repository-relative models/ checkpoint paths with forward slashes")
        if self.quality.min_mean>self.quality.max_mean:
            raise ValueError("min_mean must not exceed max_mean")
        return self

def digest(profile):
    return hashlib.sha256(json.dumps(profile,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def load_profile():
    p=ROOT/"configs"/"pipeline"/"web_model.yaml"
    return Profile.model_validate(yaml.safe_load(p.read_text(encoding="utf-8"))).model_dump()

def write_json_atomic(path,data):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def snapshot(profile,confidence=None,context=None,origin="submission"):
    p=Profile.model_validate(profile).model_dump()
    if confidence is not None:p["detection"]["confidence"]=confidence
    if context is not None:p["bunch_context"]["enabled"]=context
    p=Profile.model_validate(p).model_dump()
    data=dict(schema_version=1,origin=origin,captured_at=now(),profile_sha256=digest(p),profile=p)
    if p["pipeline"]["version"]=="V4":
        from .target_scope import full_frame_scope
        scope=full_frame_scope()
        data.update(target_scope_mode="automatic_full_frame",target_scope=scope,target_scope_sha256=digest(scope))
    return data

def job_folder(jid):return DATA/"uploads"/jid

def read_snapshot(jid):
    path=job_folder(jid)/"model_profile.json"
    if not path.is_file():return None
    data=json.loads(path.read_text(encoding="utf-8"))
    profile=Profile.model_validate(data["profile"]).model_dump()
    if data["profile_sha256"]!=digest(profile):raise ValueError("Job profile integrity mismatch")
    if profile["pipeline"]["version"]=="V4":
        from .target_scope import validate_scope,full_frame_scope
        scope=validate_scope(data.get("target_scope"))
        mode=data.get("target_scope_mode","manual_keyframes")
        if mode not in ("manual_keyframes","automatic_full_frame") or (mode=="automatic_full_frame" and scope!=full_frame_scope()):raise ValueError("Invalid target scope mode")
        if data.get("target_scope_sha256")!=digest(scope):raise ValueError("Target scope integrity mismatch")
    return data

def sha_file(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def checkpoint_info(relative):
    p=(ROOT/relative).resolve()
    if not p.is_relative_to((ROOT/"models").resolve()) or not p.is_file():
        raise FileNotFoundError("Missing or invalid checkpoint: "+relative)
    return dict(path=relative,sha256=sha_file(p),size_bytes=p.stat().st_size)

def code_fingerprint():
    files=set()
    for folder in (ROOT/"scripts"/"pipeline",ROOT/"src"):
        files.update(folder.rglob("*.py"))
    h=hashlib.sha256()
    for p in sorted(files,key=lambda x:x.relative_to(ROOT).as_posix()):
        h.update(p.relative_to(ROOT).as_posix().encode()+b"\0"+bytes.fromhex(sha_file(p)))
    return h.hexdigest()

def fingerprint(profile):
    return dict(detection=checkpoint_info(profile["detection"]["weights"]),
                classification=checkpoint_info(profile["classification"]["weights"]),
                pipeline_source_sha256=code_fingerprint())

def metadata(jid):
    """Legacy jobs use observed settings, never today's profile as historical fact."""
    try:
        snap=read_snapshot(jid)
        execution_path=job_folder(jid)/"model_execution.json"
        execution=json.loads(execution_path.read_text(encoding="utf-8")) if execution_path.is_file() else None
        settings=run_dir(jid)/"pipeline_settings.json"
        actual=json.loads(settings.read_text(encoding="utf-8")) if settings.is_file() else {}
        if snap:
            p=snap["profile"]
            return dict(version=p["pipeline"]["version"],revision=p["pipeline"]["revision"],
                detection_model=p["detection"]["model"],classification_model=p["classification"]["model"],
                det_size=p["detection"]["image_size"],cls_size=p["classification"]["image_size"],
                reid_threshold=p["reid"]["similarity_threshold"],bunch_context=p["bunch_context"]["enabled"],
                confidence=p["detection"]["confidence"],profile_sha256=snap["profile_sha256"],
                origin=snap["origin"],profile=p,target_scope_mode=snap.get("target_scope_mode","manual_keyframes" if snap.get("target_scope") else None),target_scope=snap.get("target_scope"),target_scope_sha256=snap.get("target_scope_sha256"),execution=execution,resolved_device=actual.get("resolved_device"))
        if actual:
            return dict(version=actual.get("pipeline_version"),revision=None,det_size=actual.get("det_size"),
                cls_size=actual.get("cls_size"),reid_threshold=actual.get("min_similarity"),
                bunch_context=actual.get("bunch_context"),confidence=actual.get("detector_config",{}).get("conf"),
                detection_weights=actual.get("detector_weights"),classification_weights=actual.get("classifier_weights"),classification_model=actual.get("cls_model"),
                resolved_device=actual.get("resolved_device"),origin="legacy_pipeline_settings")
    except (OSError,ValueError,KeyError,TypeError):
        return {"origin":"metadata_unavailable"}
    return {"origin":"legacy_unknown"}

def worker_arguments(profile,folder,jid,device):
    p=Profile.model_validate(profile).model_dump()
    d,c,r,b,q,k,s=(p[x] for x in ("detection","classification","reid","bunch_context","quality","crops","smoothing"))
    config={"detector":{"weights":d["weights"],"imgsz":d["image_size"],"conf":d["confidence"],"iou":d["iou"],"class_id":0},"deepsort":p["tracking"]}
    cfg=folder/"config.yaml"
    cfg.write_text(yaml.safe_dump(config),encoding="utf-8")
    args=["--video",str(folder/"input.mp4"),"--run-name",jid,"--config",str(cfg),"--device",device]
    options={"det-weights":d["weights"],"cls-weights":c["weights"],"cls-model":c["model"],"det-size":d["image_size"],"cls-size":c["image_size"],
        "detect-batch":d["batch"],"cls-batch":c["batch"],"min-similarity":r["similarity_threshold"],"min-crops":r["min_crops"],
        "class-threshold":r["class_threshold"],"context-weight":b["context_weight"],
        "min-blur":q["min_blur"],"min-mean":q["min_mean"],"max-mean":q["max_mean"],"max-clipped":q["max_clipped"],
        "crop-size":k["size"],"max-crops-per-track":k["max_per_track"],"smooth-strength":s["strength"],
        "smooth-iou":s["iou"],"interpolate-gap":s["interpolate_gap"]}
    for name,value in options.items():args.extend(["--"+name,str(value)])
    if p["pipeline"]["version"]=="V4":args.extend(["--stable-v4","--target-scope",str(folder/"model_profile.json")])
    if p["pipeline"]["revision"] in ("v4-web-003","v4-web-004","v4-web-005","v4-web-006","v4-web-007","v4-web-008","v4-web-009","v4-web-010","v4-web-011","v4-web-012","v4-web-013","v4-web-014","v4-web-015","v4-web-016","v4-web-017","v4-web-018","v4-web-019","v4-web-020","v4-web-021","v4-web-022","v4-web-023","v4-web-024"):args.append("--strict-v4-filter")
    if p["pipeline"]["revision"] in ("v4-web-005","v4-web-006","v4-web-007","v4-web-008","v4-web-009","v4-web-010","v4-web-011","v4-web-012","v4-web-013","v4-web-014","v4-web-015","v4-web-016","v4-web-017","v4-web-018","v4-web-019","v4-web-020","v4-web-021","v4-web-022","v4-web-023","v4-web-024"):args.append("--scene-reid")
    if p["pipeline"]["revision"]=="v4-web-006":args.extend(["--deep-similarity","0.8"])
    if p["pipeline"]["revision"] in ("v4-web-007","v4-web-008","v4-web-009","v4-web-010"):args.extend(["--deep-similarity","0.75"])
    if p["pipeline"]["revision"] in ("v4-web-008","v4-web-009","v4-web-010","v4-web-011","v4-web-012","v4-web-013","v4-web-014","v4-web-015","v4-web-016","v4-web-017","v4-web-018","v4-web-019","v4-web-020","v4-web-021","v4-web-022","v4-web-023","v4-web-024"):args.append("--closeup-filter")
    if p["pipeline"]["revision"]=="v4-web-011":args.append("--relaxed-reid")
    if p["pipeline"]["revision"] in ("v4-web-012","v4-web-013","v4-web-014","v4-web-015","v4-web-016","v4-web-017","v4-web-018","v4-web-019","v4-web-020","v4-web-021","v4-web-022","v4-web-023","v4-web-024"):args.append("--balanced-v4")
    if p["pipeline"]["revision"] in ("v4-web-013","v4-web-014","v4-web-015","v4-web-016","v4-web-017","v4-web-018","v4-web-019","v4-web-020","v4-web-021","v4-web-022","v4-web-023","v4-web-024"):args.append("--fast-runtime")
    if p["pipeline"]["revision"] in ("v4-web-014","v4-web-015","v4-web-016","v4-web-017","v4-web-018","v4-web-019","v4-web-020","v4-web-021","v4-web-022","v4-web-023","v4-web-024"):args.append("--scene-consensus")
    if p["pipeline"]["revision"] in ("v4-web-015","v4-web-016","v4-web-017"):args.append("--force-bunch-majority")
    if p["pipeline"]["revision"] in ("v4-web-016","v4-web-017","v4-web-018","v4-web-019","v4-web-020","v4-web-021","v4-web-022","v4-web-023","v4-web-024"):args.append("--repair-duplicate-overlap")
    if p["pipeline"]["revision"] in ("v4-web-017","v4-web-018","v4-web-019","v4-web-020","v4-web-021","v4-web-022","v4-web-023","v4-web-024"):args.append("--repair-sparse-overlap")
    if p["pipeline"]["revision"] in ("v4-web-018","v4-web-019","v4-web-020","v4-web-021","v4-web-022","v4-web-023","v4-web-024"):args.append("--maturity-evidence")
    if p["pipeline"]["revision"]=="v4-web-019":args.append("--temporal-maturity")
    if p["pipeline"]["revision"] in ("v4-web-020","v4-web-021","v4-web-022","v4-web-023","v4-web-024"):args.append("--independent-size")
    if p["pipeline"]["revision"] in ("v4-web-021","v4-web-022","v4-web-023","v4-web-024"):args.append("--exclude-nearby-size-refs")
    if p["pipeline"]["revision"] in ("v4-web-022","v4-web-023","v4-web-024"):args.append("--bunch-first-size")
    if p["pipeline"]["revision"] in ("v4-web-023","v4-web-024"):args.append("--repair-bracketed-overlap")
    if p["pipeline"]["revision"]=="v4-web-024":args.extend(["--min-global-frame-ratio","0.04"])
    # Preserve the behavior of already-frozen historical profiles only.
    if p["pipeline"]["revision"] in ("v4-web-003","v4-web-004","v4-web-005","v4-web-006","v4-web-007","v4-web-008","v4-web-009"):args.append("--legacy-brown-filter")
    if b["enabled"]:args.append("--bunch-context")
    if not q["enabled"]:args.append("--no-quality-filter")
    return args
