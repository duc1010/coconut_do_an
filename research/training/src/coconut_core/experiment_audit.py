"""Read-only dataset validation and reproducible architecture reporting.

Used by train_cls.py and train_det.py. Does not edit source datasets.
"""
from __future__ import annotations
import csv
import json
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path

import torch
import yaml

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
CLASS_NAMES = ('coconut_flower', 'mature_coconut', 'young_coconut')


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def describe_model(model, output_dir, extra=None):
    """Write exact module tree and parameter counts, not guessed layer counts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'architecture.txt').write_text(str(model), encoding='utf-8')
    with (out / 'architecture_layers.csv').open('w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(['name', 'type', 'direct_parameters', 'direct_trainable_parameters'])
        for name, layer in model.named_modules():
            parameters = list(layer.parameters(recurse=False))
            writer.writerow([name or '(root)', layer.__class__.__name__,
                             sum(p.numel() for p in parameters),
                             sum(p.numel() for p in parameters if p.requires_grad)])
    write_json(out / 'architecture_summary.json', {
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        **(extra or {}),
    })


def detection_dirs(root, split):
    root = Path(root)
    layout_new = (root / split / 'images', root / split / 'labels')
    layout_old = (root / 'images' / split, root / 'labels' / split)
    if all(p.is_dir() for p in layout_new):
        return layout_new
    if all(p.is_dir() for p in layout_old):
        return layout_old
    raise FileNotFoundError(
        f'Detection split {split}: expected {layout_new} OR {layout_old}'
    )


def validate_detection(root):
    """Strictly check every YOLO label without decoding/resizing any image."""
    root = Path(root).resolve()
    report = {'root': str(root), 'splits': {}}
    for split in ('train', 'val', 'test'):
        image_dir, label_dir = detection_dirs(root, split)
        images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not images:
            raise ValueError(f'No images in {image_dir}')
        nboxes = 0
        empty = 0
        for im in images:
            label = label_dir / (im.stem + '.txt')
            if not label.is_file():
                raise FileNotFoundError(f'Missing label for {im.name}: {label}')
            rows = [row.strip() for row in label.read_text(encoding='utf-8-sig').splitlines() if row.strip()]
            if not rows:
                empty += 1
            for i, row in enumerate(rows, 1):
                parts = row.split()
                if len(parts) != 5:
                    raise ValueError(f'{label}:{i}: expected 5 values')
                try:
                    c = int(parts[0]); x, y, w, h = (float(v) for v in parts[1:])
                except ValueError as ex:
                    raise ValueError(f'{label}:{i}: nonnumeric class/bbox') from ex
                if c != 0 or w <= 0 or h <= 0 or any(not 0 <= v <= 1 for v in (x, y, w, h)) or (x - w / 2) < -0.001 or (x + w / 2) > 1.001 or (y - h / 2) < -0.001 or (y + h / 2) > 1.001:
                    raise ValueError(f'{label}:{i}: invalid one-class YOLO box {row}')
                nboxes += 1
        report['splits'][split] = {'images': len(images), 'boxes': nboxes, 'empty_labels': empty,
                                    'images_dir': str(image_dir), 'labels_dir': str(label_dir)}
    return report


def validate_classification(root):
    """Count files and ensure exactly the expected ImageFolder class names."""
    root = Path(root).resolve()
    report = {'root': str(root), 'splits': {}}
    for split in ('train', 'val', 'test'):
        directory = root / split
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        found = tuple(sorted(p.name for p in directory.iterdir() if p.is_dir()))
        if found != CLASS_NAMES:
            raise ValueError(f'{directory}: class folders {found} != {CLASS_NAMES}')
        counts = {name: sum(p.suffix.lower() in IMAGE_EXTS for p in (directory/name).iterdir())
                  for name in CLASS_NAMES}
        if any(count == 0 for count in counts.values()):
            raise ValueError(f'{split}: empty class: {counts}')
        report['splits'][split] = counts
    return report


def detector_data_yaml(root, output_dir):
    """Generate a NEW YAML in results; source dataset never modified."""
    root = Path(root).resolve()
    images = {}
    for split in ('train', 'val', 'test'):
        image_dir, _ = detection_dirs(root, split)
        images[split] = image_dir.relative_to(root).as_posix()
    output = Path(output_dir) / 'detection_v4_data.yaml'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump({'path': root.as_posix(), **images, 'nc': 1,
                                      'names': {0: 'coconut_object'}}, sort_keys=False), encoding='utf-8')
    return output


def environment_metadata(config, dataset_report=None):
    proc = subprocess.run(['git', 'rev-parse', 'HEAD'], text=True, capture_output=True)
    return {
        'config': config,
        'dataset': dataset_report,
        'python': sys.version,
        'torch': torch.__version__,
        'torchvision': __import__('torchvision').__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'git_commit': proc.stdout.strip() if proc.returncode == 0 else None,
        'platform': platform.platform(),
        'command': sys.argv,
    }
