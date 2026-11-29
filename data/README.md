# Dataset layout

No dataset is tracked in Git. Authorized data are supplied by the project team; see [artifact handover](../docs/ARTIFACT_HANDOVER.md).

```text
data/
  detection/processed/dataset_split_one_class_v4/
  classification/processed/dataset_classification_augmented_v2/
  Ground Truth video MP4/<count-label>/<count-label>.mp4
```

Detection V4 uses one coconut_object class (fruit and flower structures). Classification V2 augmented uses coconut_flower, mature_coconut and young_coconut. Both have train/val/test splits; preserve original split assignments and provenance. Detection training format is YOLO images/labels; classification training uses class directories. The actual historical training config is in [research/training](../research/training/). Verify dataset counts using the original manifests and never infer biological ground truth from predictions.

Inference requires only the selected weights and input MP4, not the training datasets. The batch evaluation guide describes reference count labels and ambiguous cases.
