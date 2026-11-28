"""Extract exactly the selected best checkpoints from trusted local run ZIPs.
Run from the repository root. No full archive extraction or overwrite.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def candidates(archives, suffix):
    matches = []
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                parts = PurePosixPath(member.filename.replace("\\", "/")).parts
                if not member.is_dir() and tuple(parts[-len(suffix):]) == suffix:
                    matches.append((archive, member.filename))
    return matches

def choose(matches, label):
    if len(matches) != 1:
        raise SystemExit(f"{label}: expected exactly one candidate, found {len(matches)}. Use --list then specify --mobile-archive or --det-archive.")
    return matches[0]

def copy_member(candidate, dest):
    with zipfile.ZipFile(candidate[0]) as z, z.open(candidate[1]) as source, dest.open("xb") as target:
        shutil.copyfileobj(source, target, 1024*1024)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list",action="store_true")
    parser.add_argument("--mobile-archive",type=Path)
    parser.add_argument("--det-archive",type=Path)
    args=parser.parse_args()
    archives=sorted((ROOT/"runs").glob("*.zip"))
    dets=[p for p in archives if p.name.startswith("improved_v2_v4_30")]
    mobiles=[p for p in archives if p.name.startswith("baseline_v1_768")]
    d=candidates([args.det_archive] if args.det_archive else dets,("yolov8s","fit","weights","best.pt"))
    c=candidates([args.mobile_archive] if args.mobile_archive else mobiles,("mobilenet_v2","best.pth"))
    for label, matches in (("YOLOv8s Refined",d),("MobileNetV2",c)):
        for archive,member in matches:
            print(label,archive,member,sep=" | ")
    if args.list:return
    det,cls=choose(d,"YOLOv8s Refined"),choose(c,"MobileNetV2")
    from ultralytics import YOLO
    import torch
    from PIL import Image
    from src.coconut_cls.inference import CoconutClassifier
    import math
    targets=[ROOT/"models/detection/yolov8s_refined_best.pt",ROOT/"models/classification/mobilenet_v2_best.pth"]
    manifest=ROOT/"models/selected_v4_web_009.json"
    if any(p.exists() for p in [*targets,manifest]):
        raise SystemExit("New destination already exists. Refusing to overwrite; inspect existing files first.")
    for p in targets:p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/"models") as folder:
        temporary=[Path(folder)/p.name for p in targets]
        for source,dst in zip((det,cls),temporary):copy_member(source,dst)
        model=YOLO(str(temporary[0]))
        train_args=model.ckpt.get("train_args") or {}
        size=train_args.get("imgsz")
        if size not in (768,[768,768],(768,768)) or model.task!="detect" or len(model.names)!=1:
            raise ValueError(f"Unexpected detector task/size/classes: {model.task}, {size}, {model.names}")
        if str(model.names[0])!="coconut_object":
            raise ValueError(f"Unexpected detector class: {model.names}")
        # CPU smoke: no dataset required; trust only the team's own training artifacts.
        result=model.predict(source=Image.new("RGB",(768,768),(114,114,114)),imgsz=768,rect=False,device="cpu",verbose=False)
        if len(result)!=1:raise ValueError("Detector smoke failed")
        del model,result
        meta=torch.load(temporary[1],map_location="cpu",weights_only=True)
        config=meta.get("config",{})
        if config.get("classification_root")!="data/classification/processed/dataset_classification_augmented_v2":
            raise ValueError("MobileNetV2 checkpoint does not identify the expected V2 dataset")
        record={"model_name":meta.get("model_name"),"epoch":meta.get("epoch"),"best_metric":meta.get("best_metric"),"training_size":config.get("size"),"training_output":config.get("output_root")}
        del meta
        classifier=CoconutClassifier(str(temporary[1]),768,"cpu",model_name="mobilenet_v2")
        prediction=classifier.predict_batch([Image.new("RGB",(384,768),(114,114,114))],include_embedding=True)[0]
        if len(prediction["embedding"])!=512 or not all(math.isfinite(x) for x in prediction["embedding"]) or not all(math.isfinite(x) for x in prediction["probabilities"].values()):
            raise ValueError("MobileNetV2 inference smoke failed")
        data={"revision":"v4-web-009","classification_training":record,"checkpoints":[]}
        for source,temp,target in zip((det,cls),temporary,targets):
            data["checkpoints"].append({"archive":str(source[0]),"member":source[1],"path":target.relative_to(ROOT).as_posix(),"sha256":digest(temp),"bytes":temp.stat().st_size})
        # All validation done before installing; old filenames are untouched.
        for temp,target in zip(temporary,targets):temp.replace(target)
        manifest.write_text(json.dumps(data,indent=2),encoding="utf-8")
        print(json.dumps(data,indent=2))
        print("CHECKPOINT INSTALL AND CPU SMOKE PASS")

if __name__=="__main__":
    import sys
    sys.path.insert(0,str(ROOT))
    main()
