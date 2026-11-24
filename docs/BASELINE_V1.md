# Baseline V1 — 768×768

## Protocol
- Old data: `data/detection/processed/dataset_split_one_class_v4` and `data/classification/processed/dataset_classification_augmented_v2`.
- No source image, label or split modifications. Detection working cache under runs. Lanczos letterbox, RGB pad 114. All six input sizes 768, ImageNet/COCO pretrained as appropriate. Seed 42, 100 epochs, early stopping disabled. Existing Attention experiment is historical, not official baseline results.
- Evidence: `docs/baseline_input_audit.json` (train only, 1,326 detection images/11,655 boxes; 9,032 classification images). At 768, 1.01% boxes short side <16px, 5.05% <24px; 960 uses 56.25% more pixels. Geometric rationale, not a proven performance optimum.
- Faster R-CNN VGG16/channel attention/ROI pooling and MobileNetV2 GMP/Dense 256/512 approximate referenced papers; torchvision freezing of 10 blocks is an adaptation, not equivalent to 100 Keras layers. PyTorch normalization and framework augmentations differ from paper. Classification online augmentation off because source augmented V2. Detectors use their own augmentations. No claim of exact reproduction or perfectly controlled architecture-only comparison.
- Best weights selected by validation; test evaluated in official run, not smoke. Use test once after protocol is fixed. mAP uses common maxDet300 evaluator (not standard COCO maxDet100). Classifier uses macro F1 selection; YOLO vendor selects best per vendor fitness.

## Commands (repo root, activated environment)

```powershell
python -m pip install torchmetrics pycocotools pytest
python train_cls.py --preflight
python train_det.py --preflight
python -m pytest -q tests/test_baseline_geometry.py tests/test_baseline_models.py
# clean vendor only if missing; don't patch with ECA
git clone --branch v7.0 --depth 1 https://github.com/ultralytics/yolov5.git third_party/yolov5_baseline
python -m pip install -r requirements-baseline.txt
# Review vendor dependencies with pip --dry-run before installing anything else.
python train_det.py --model yolov8s --config configs/baseline/v1_smoke.yaml
python train_cls.py --model mobilenet_v2 --config configs/baseline/v1_smoke.yaml
# after checking all models and GPU:
python train_det.py --all
python train_cls.py --all
```

Run output: `runs/baseline_v1_768/<model>`, smoke output separate. Runs refuse existing model directories to prevent overwrite. Epoch-boundary resume is implemented; verify interruption and resume on the rental GPU before long runs. See [training protocol](BASELINE_TRAINING_PROTOCOL.md). Existing configs and scripts preserved in `legacy/pre_baseline_v1` for audit, not guaranteed runnable from archived path. Legacy factory/transforms remain available explicitly for old checkpoints; new classifier adapter in `src/coconut_cls/inference/baseline_predictor.py`. Detection video integration and timing benchmarks are not yet validated. No full GPU or vendor training has been performed here.
