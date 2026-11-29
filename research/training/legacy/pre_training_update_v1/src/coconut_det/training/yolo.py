"""YOLO vendor-specific training, checkpoint loading and common evaluation."""
import os
import subprocess
import sys
import torch
from src.coconut_core.baseline_config import ROOT
from src.coconut_core.experiment_audit import detector_data_yaml, describe_model, write_json
from src.coconut_det.evaluation.metrics import evaluate_det
from src.coconut_det.evaluation.predictions import yolo_pairs

def yolo_run(model_name, c, out, device, cache):
    data = detector_data_yaml(cache, out)
    dev = '0' if device.type == 'cuda' else 'cpu'
    if model_name == 'yolov5s':
        repo = ROOT / c['yolov5_repo']
        if not (repo / 'train.py').exists():
            raise FileNotFoundError('Clone clean official YOLOv5 v7.0 first')
        if 'C3ECA' in (repo / 'models/common.py').read_text(encoding='utf-8'):
            raise RuntimeError('Baseline requires clean YOLOv5, not Attention-patched vendor')
        # v7.0 uses pickle-based checkpoints: trust only official/local generated weights.
        env = dict(os.environ)
        env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
        cmd = [sys.executable, str(repo / 'train.py'), '--weights', 'yolov5s.pt', '--optimizer', 'SGD', '--data', str(data), '--imgsz', str(c['size']), '--epochs', str(c['epochs']), '--batch-size', str(c['batch'][model_name]), '--project', str(out), '--name', 'fit', '--exist-ok', '--patience', str(c['epochs'] + 1), '--seed', str(c['seed']), '--device', dev, '--workers', str(c['workers']), '--save-period', '5']
        subprocess.run(cmd, cwd=repo, env=env, check=True)
        previous = os.environ.get('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD')
        os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
        try:
            m = torch.hub.load(str(repo), 'custom', path=str(out / 'fit/weights/best.pt'), source='local')
            describe_model(m, out, {'input_size': c['size']})
            write_json(out / 'val_metrics.json', evaluate_det(yolo_pairs(m, cache, c, device, 5, 'val'), c))
            if c['evaluate_test']:
                write_json(out / 'test_metrics.json', evaluate_det(yolo_pairs(m, cache, c, device, 5, 'test'), c))
        finally:
            if previous is None:
                os.environ.pop('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', None)
            else:
                os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = previous
    else:
        from ultralytics import YOLO
        m = YOLO('yolov8s.pt')
        m.train(data=str(data), imgsz=c['size'], epochs=c['epochs'], batch=c['batch'][model_name], device=dev, workers=c['workers'], seed=c['seed'], patience=c['epochs'] + 1, project=str(out), name='fit', exist_ok=True, save_period=5, rect=False, multi_scale=False)
        m = YOLO(str(out / 'fit/weights/best.pt'))
        describe_model(m.model, out, {'input_size': c['size']})
        write_json(out / 'val_metrics.json', evaluate_det(yolo_pairs(m, cache, c, device, 8, 'val'), c))
        if c['evaluate_test']:
            write_json(out / 'test_metrics.json', evaluate_det(yolo_pairs(m, cache, c, device, 8, 'test'), c))
