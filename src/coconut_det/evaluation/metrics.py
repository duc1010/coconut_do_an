"""Common AP and score-threshold metrics for all three one-class detectors."""
import torch
from torchvision.ops import box_iou

def make_metric():
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
    return MeanAveragePrecision(box_format='xyxy', iou_type='bbox', max_detection_thresholds=[1, 10, 300])

def evaluate_det(pairs, c):
    metric = make_metric()
    tp = fp = fn = 0
    for pred, tgt in pairs:
        pred = {k: v.detach().cpu() for k, v in pred.items() if k in ('boxes', 'scores', 'labels')}
        tgt = {k: v.detach().cpu() for k, v in tgt.items() if k in ('boxes', 'labels')}
        pred['labels'] = torch.zeros_like(pred['labels'])
        tgt['labels'] = torch.zeros_like(tgt['labels'])
        metric.update([pred], [tgt])
        idx = torch.argsort(pred['scores'], descending=True)
        matched = set()
        for i in idx.tolist():
            if pred['scores'][i] < c['confidence']:
                continue
            available = [j for j in range(len(tgt['boxes'])) if j not in matched]
            if available:
                ious = box_iou(pred['boxes'][i:i + 1], tgt['boxes'][available])[0]
                v, j = ious.max(0)
                if v >= 0.5:
                    matched.add(available[int(j)])
                    tp += 1
                    continue
            fp += 1
        fn += len(tgt['boxes']) - len(matched)
    r = metric.compute()
    p = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {'map50_95_maxdet300': float(r['map']), 'map50_maxdet300': float(r['map_50']), 'precision': p, 'recall': recall, 'f1': 2 * p * recall / max(1e-12, p + recall), 'tp': tp, 'fp': fp, 'fn': fn}
