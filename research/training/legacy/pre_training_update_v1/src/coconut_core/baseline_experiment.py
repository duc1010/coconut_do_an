"""Experiment orchestration; owns no model, geometry or training algorithms."""
import json
import torch
from src.coconut_core.baseline_config import ROOT, CLASSIFIERS
from src.coconut_core.baseline_runtime import seed_all
from src.coconut_core.experiment_audit import validate_classification, validate_detection, environment_metadata, write_json


def preflight(c,model=None):
    report={}
    if model is None or model in CLASSIFIERS:
        report['cls']=validate_classification(ROOT/c['classification_root'])
    if model is None or model not in CLASSIFIERS:
        report['det']=validate_detection(ROOT/c['detection_root'])
    print(json.dumps(report,indent=2),flush=True)
    return report


def run(a,c):
    if a.preflight:
        preflight(c,a.model)
        return
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed_all(c['seed'])
    if a.smoke:
        smoke(a.model,c,device)
        return
    if device.type!='cuda' and not a.allow_cpu:
        raise RuntimeError('CUDA unavailable; CPU training disabled by default')
    report=preflight(c,a.model)
    root=ROOT/c['output_root']; out=root/a.model
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'run_metadata.json',environment_metadata(c,report))
    if a.model in CLASSIFIERS:
        from src.coconut_cls.training.engine import classifier_run
        classifier_run(a.model,c,out,device)
    else:
        from src.coconut_det.data.cache import prepare_cache
        cache=prepare_cache(ROOT/c['detection_root'],root/'_letterbox768',c['size'])
        if a.model=='fasterrcnn_vgg16':
            from src.coconut_det.training.fasterrcnn import frcnn_run
            frcnn_run(a.model,c,out,device,cache)
        else:
            from src.coconut_det.training.yolo import yolo_run
            yolo_run(a.model,c,out,device,cache)


def smoke(model,c,device):
    s=c['size']
    with torch.inference_mode():
        if model in CLASSIFIERS:
            from src.coconut_cls.models.factory import classifier
            m=classifier(model,pretrained=False).to(device).eval()
            output=m(torch.zeros(1,3,s,s,device=device))
            assert tuple(output.shape)==(1,3)
            print(f'{model}: logits {tuple(output.shape)}')
        elif model=='fasterrcnn_vgg16':
            from src.coconut_det.models.fasterrcnn import detector
            m=detector(s,pretrained=False,attention=c['fasterrcnn_paper_attention']).to(device).eval()
            result=m([torch.zeros(3,s,s,device=device)])[0]
            assert result['boxes'].ndim==2 and result['boxes'].shape[1]==4
            print(f'{model}: boxes {tuple(result["boxes"].shape)}')
        elif model=='yolov8s':
            from ultralytics import YOLO
            m=YOLO('yolov8s.yaml').model.to(device).eval()
            m(torch.zeros(1,3,s,s,device=device))
            print('YOLOv8s graph forward passed')
        else:
            raise ValueError('YOLOv5 v7.0 requires clean vendor and one-epoch smoke training')
