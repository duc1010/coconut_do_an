# Coconut — Baseline V1

Six initial official experiment models: YOLOv5s, YOLOv8s, Faster R-CNN VGG16+paper channel attention, MobileNetV2 with paper-inspired head, ResNet50, ResNet101. All use 768×768 inputs, original V4 detection and augmented V2 classification splits. These are paper-inspired adaptations, not exact reproductions or the later proposed ECA/CBAM variants.

## Start

```powershell
python train_cls.py --preflight
python train_det.py --preflight
python -m pytest -q tests/test_baseline_geometry.py tests/test_baseline_models.py
python train_cls.py --model mobilenet_v2 --smoke
python train_det.py --model fasterrcnn_vgg16 --smoke
```

See [Baseline V1 guide](docs/BASELINE_V1.md). Historical source is preserved in `legacy/pre_baseline_v1/`; legacy inference interfaces remain available for old weights. Existing video pipeline is not yet migrated to Baseline V1.
