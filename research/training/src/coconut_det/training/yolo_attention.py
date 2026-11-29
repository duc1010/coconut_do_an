"""Train proposed YOLOv5s/YOLOv8s with ECA using the existing train_det.py runner.

This module never touches datasets or historical checkpoints. YOLOv5 requires
an explicit, backed-up patch of vendored v7.0 code before training.
"""
from pathlib import Path
import os
import subprocess
import sys

import torch
import yaml

from src.coconut_core.experiment_audit import (
    detector_data_yaml, describe_model, write_json,
)
from src.coconut_det.models.attention import YOLOAttentionAfter
from src.coconut_det.models.yolov5_eca import architecture_yaml, patch_repo


def _check_empty_run(run_dir, resume):
    if run_dir.exists() and not resume and any(run_dir.iterdir()):
        raise FileExistsError(f'Output already contains files: {run_dir}. Use a new project name.')


def _letterbox_yolov5_hyp(repo, run_dir):
    """Use official v7.0 hyp; disable geometric augmentations that deform/crop scenes."""
    upstream = repo / "data" / "hyps" / "hyp.scratch-low.yaml"
    if not upstream.is_file():
        raise FileNotFoundError(
            f"Official YOLOv5 v7.0 hyperparameters missing: {upstream}"
        )
    cfg = yaml.safe_load(upstream.read_text(encoding="utf-8"))
    cfg.update({
        "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
        "scale": 0.0, "translate": 0.0, "degrees": 0.0,
        "shear": 0.0, "perspective": 0.0,
    })
    path = run_dir / "letterbox_preserve_ratio_hyp.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def train_yolov5_proposed(config, output_root, device):
    """Requires third_party/yolov5 official v7.0 patched explicitly by user."""
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    repo = PROJECT_ROOT / 'third_party' / 'yolov5'
    state = patch_repo(repo, apply=False)
    if not state['already_patched']:
        raise RuntimeError('YOLOv5 ECA not installed. First run:\n'
                           'python -m src.coconut_det.models.yolov5_eca --repo third_party/yolov5 --check\n'
                           'then explicitly apply with --apply (creates source backups)')
    output_root = Path(output_root)
    run_dir = output_root / 'yolov5s'
    resume_requested = bool(config['training'].get('resume', False))
    resume = resume_requested and (run_dir / 'weights' / 'last.pt').is_file()
    _check_empty_run(run_dir, resume_requested)
    run_dir.mkdir(parents=True, exist_ok=True)
    arch = architecture_yaml(repo, run_dir / 'yolov5s_eca.yaml', proposed=True)
    data = detector_data_yaml(PROJECT_ROOT / config['data']['root'], run_dir)
    if config['data'].get('input_policy') != 'letterbox_square_preserve_ratio':
        raise ValueError('YOLOv5s needs full-scene square letterbox policy.')
    hyp_path = _letterbox_yolov5_hyp(repo, run_dir)
    if resume:
        last = run_dir / 'weights' / 'last.pt'
        if not last.is_file():
            raise FileNotFoundError(last)
        cmd = [sys.executable, 'train.py', '--resume', str(last)]
    else:
        cmd = [sys.executable, 'train.py', '--data', str(data), '--cfg', str(arch),
               '--weights', 'yolov5s.pt', '--imgsz', str(config['data']['image_size']),
               '--hyp', str(hyp_path),
               '--epochs', '100', '--patience', '101',
               '--batch-size', str(config['yolov5']['batch_size']),
               '--project', str(output_root), '--name', 'yolov5s', '--exist-ok',
               '--seed', str(config['training']['seed']),
               '--save-period', str(config['checkpoint']['save_every']),
               '--device', '0' if device.type == 'cuda' else 'cpu']
    write_json(run_dir / 'experiment_architecture.json', {
        'model': 'YOLOv5s + C3ECA', 'attention': 'C3ECA at backbone positions 4 and 6',
        'data_yaml': str(data), 'architecture_yaml': str(arch), 'epochs': 100,
        'source_repo': str(repo), 'initialization': 'official yolov5s.pt pretrained weights',
        'input_policy': 'letterbox_square_preserve_ratio',
        'note': 'One full-scene 1080x1080 letterbox per image; preserve aspect ratio and boxes. YOLO stride may pad/round to 1088.',
        'hyperparameter_yaml': str(hyp_path),
    })
    env = os.environ.copy()
    major, minor = (int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
    if (major, minor) >= (2, 6):
        # Legacy YOLOv5 uses pickle checkpoints; trusted upstream/self-created weights only.
        env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
        print('YOLOv5 trusted-weight deserialization enabled ONLY in this subprocess.')
    subprocess.run(cmd, cwd=repo, env=env, check=True)
    return run_dir / 'weights' / 'best.pt'


def train_yolov8_proposed(config, output_root, device):
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    PROJECT_ROOT = Path(__file__).resolve().parents[3]

    run_dir = Path(output_root) / 'yolov8s'
    resume_requested = bool(config['training'].get('resume', False))
    resume = resume_requested and (run_dir / 'weights' / 'last.pt').is_file()
    _check_empty_run(run_dir, resume_requested)
    run_dir.mkdir(parents=True, exist_ok=True)
    data = detector_data_yaml(PROJECT_ROOT / config['data']['root'], run_dir)
    if config['data'].get('input_policy') != 'letterbox_square_preserve_ratio':
        raise ValueError('YOLOv8s needs full-scene square letterbox policy.')

    class ECADetectionTrainer(DetectionTrainer):
        """Attach ECA AFTER the P3 C2f while keeping graph routing metadata."""
        def get_model(self, cfg=None, weights=None, verbose=True):
            network = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            module = network.model[15]
            if not isinstance(module, YOLOAttentionAfter):
                if module.__class__.__name__ != 'C2f' or not hasattr(module.cv2, 'conv'):
                    raise RuntimeError('YOLOv8 model[15] is not the expected C2f; do not train')
                c = module.cv2.conv.out_channels
                network.model[15] = YOLOAttentionAfter(module, c)
            return network

    if resume:
        model_file = run_dir / 'weights' / 'last.pt'
        if not model_file.exists():
            raise FileNotFoundError(model_file)
        model = YOLO(str(model_file))
    else:
        model = YOLO('yolov8s.pt')

    write_json(run_dir / 'experiment_architecture.json', {
        'model': 'YOLOv8s + ECA', 'attention': 'ECA after backbone/neck P3 C2f module index 15',
        'attention_channels': 128, 'data_yaml': str(data), 'epochs': 100,
        'initialization': 'official yolov8s.pt pretrained weights',
        'input_policy': 'letterbox_square_preserve_ratio',
        'note': 'Full-scene 1080 letterbox; no independent X/Y stretching or tile cropping. YOLO internal stride may round to 1088.',
    })
    model.train(trainer=ECADetectionTrainer,
                data=str(data), imgsz=int(config['data']['image_size']),
                mosaic=0.0, mixup=0.0, copy_paste=0.0,
                scale=0.0, translate=0.0, degrees=0.0,
                shear=0.0, perspective=0.0, multi_scale=False,
                close_mosaic=0,
                epochs=100, patience=101,
                batch=int(config['yolov8']['batch_size']),
                project=str(output_root), name='yolov8s', exist_ok=True,
                save=True, save_period=int(config['checkpoint']['save_every']),
                seed=int(config['training']['seed']),
                device=0 if device.type == 'cuda' else 'cpu',
                val=True, plots=True, resume=resume)
    if model.trainer is not None:
        describe_model(model.trainer.model, run_dir, {
            'architecture': 'YOLOv8s + ECA at module 15', 'attention': 'ECA',
        })
    return run_dir / 'weights' / 'best.pt'


def smoke_yolov8_graph():
    """Run CPU forward before GPU renting, without downloading weights."""
    from ultralytics import YOLO
    model = YOLO('yolov8s.yaml').model.eval()
    module = model.model[15]
    if module.__class__.__name__ != 'C2f' or not hasattr(module.cv2, 'conv'):
        raise RuntimeError('Unexpected Ultralytics YOLOv8s layout')
    model.model[15] = YOLOAttentionAfter(module, module.cv2.conv.out_channels)
    with torch.no_grad():
        output = model(torch.zeros(1, 3, 256, 256))
    return True
