# Baseline V1 training protocol (pre-rental review)

- Same original splits, 768 square, 100 epochs, seed 42. No dataset or checkpoint changes.
- YOLOv5s: official v7.0 pinned commit `915bbf294bb74c859f0b41f1c23bc395014ea679`, SGD and native accumulation/AMP, explicit `data/hyps/hyp.scratch-low.yaml`.
- YOLOv8s: fixed AdamW, lr0 0.002, momentum 0.9 (from smoke optimizer log); explicit warmup bias LR 0.0 and augmentation settings from smoke args. This is a protocol decision, not a validated optimum. One-epoch smoke closes mosaic immediately; longer runs retain the configured close_mosaic behavior.
- Faster R-CNN: SGD 0.001, momentum 0.9, weight decay 0.0005; training horizontal flip probability 0.5.
- MobileNetV2: RMSprop 2e-5, FP32. ResNet50/101: Adam 1e-5, AMP initial scale 128. Classification online augmentation off; existing augmented V2 dataset.
- Baseline comparisons are paper-inspired and framework-specific, not controlled architecture-only ablations.
- Epoch-level resume implemented, real interrupted GPU run not yet verified. YOLO native checkpoints stripped on normal completion; completed runs are not resumable.
- Monitor validation during the first epochs; do not interpret 1-epoch smoke as final accuracy. Test only for the fixed final protocol.
- YOLOv5 actual training and remaining full-epoch tests pending.
- EDA canonical executable path: `scripts/eda/audit_baseline_input_size.py`; run plot script using the JSON in `scripts/eda/`. Legacy archives and separate data-cleaning experiments are preserved.

## YOLOv8 options

```yaml
hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
degrees: 0.0
translate: 0.1
scale: 0.5
shear: 0.0
perspective: 0.0
flipud: 0.0
fliplr: 0.5
mosaic: 1.0
mixup: 0.0
copy_paste: 0.0
close_mosaic: 10
warmup_epochs: 3.0
warmup_momentum: 0.8
weight_decay: 0.0005
lrf: 0.01
cutmix: 0.0
bgr: 0.0
copy_paste_mode: flip
optimizer: AdamW
lr0: 0.002
momentum: 0.9
warmup_bias_lr: 0.0
```

## YOLOv5 vendor hyperparameters

```yaml
lr0: 0.01
lrf: 0.01
momentum: 0.937
weight_decay: 0.0005
warmup_epochs: 3.0
warmup_momentum: 0.8
warmup_bias_lr: 0.1
box: 0.05
cls: 0.5
cls_pw: 1.0
obj: 1.0
obj_pw: 1.0
iou_t: 0.2
anchor_t: 4.0
fl_gamma: 0.0
hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
degrees: 0.0
translate: 0.1
scale: 0.5
shear: 0.0
perspective: 0.0
flipud: 0.0
fliplr: 0.5
mosaic: 1.0
mixup: 0.0
copy_paste: 0.0
```
