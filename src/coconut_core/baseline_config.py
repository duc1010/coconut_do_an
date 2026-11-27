"""Single experiment config; resolve all paths relative to repository root."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
MODELS = ('yolov5s','yolov8s','fasterrcnn_vgg16','mobilenet_v2','resnet50','resnet101')
CLASSIFIERS = MODELS[3:]
SPLITS = ('train','val','test')
CLASSES = ('coconut_flower','mature_coconut','young_coconut')


def load_config(path):
    with Path(path).open(encoding='utf-8') as f:
        c = yaml.safe_load(f)
    if c['size'] != 768 or c['size'] % 32:
        raise ValueError('Paper-inspired baseline protocol requires 768 x 768')
    if c['epochs'] not in (1,100):
        raise ValueError('Use the one-epoch smoke or 100-epoch baseline config')
    if c['epochs'] == 1 and c['evaluate_test']:
        raise ValueError('Smoke experiments cannot evaluate test')
    if set(c['batch']) != set(MODELS) or any(int(v)<1 for v in c['batch'].values()):
        raise ValueError('Specify positive batch sizes for all models')
    if c['max_detections'] != 100:
        raise ValueError('Shared evaluator expects maxDet=100')
    c.setdefault('accumulate', 1)
    if not isinstance(c['accumulate'],int) or c['accumulate']<1:
        raise ValueError('accumulate must be a positive integer')
    return c
