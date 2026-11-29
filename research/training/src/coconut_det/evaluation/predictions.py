"""Adapters from detector-specific outputs to the common evaluator format."""
import torch
from src.coconut_det.data.dataset import DetectionSet

@torch.inference_mode()
def frcnn_pairs(model, loader, device):
    model.eval()
    for xs, ts in loader:
        for p, t in zip(model([x.to(device) for x in xs]), ts):
            yield (p, t)

@torch.inference_mode()
def yolo_pairs(m, cache, c, device, version, split):
    ds = DetectionSet(cache, split)
    if version == 5:
        m.conf = c['inference_confidence']
        m.iou = c['nms_iou']
        m.max_det = c['max_detections']
        m.to(device).eval()
    for i, path in enumerate(ds.files):
        _, t = ds[i]
        if version == 5:
            r = m(str(path), size=c['size']).xyxy[0].detach().cpu()
            p = {'boxes': r[:, :4], 'scores': r[:, 4], 'labels': r[:, 5].long()}
        else:
            r = m.predict(str(path), imgsz=c['size'], rect=False, conf=c['inference_confidence'], iou=c['nms_iou'], max_det=c['max_detections'], device=0 if device.type == 'cuda' else 'cpu', verbose=False)[0].boxes
            p = {'boxes': r.xyxy.cpu(), 'scores': r.conf.cpu(), 'labels': r.cls.long().cpu()}
        yield (p, t)
