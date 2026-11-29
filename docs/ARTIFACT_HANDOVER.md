# Artifact handover and access

GitHub contains source code only. The evaluator must receive authorized access to the two model files (or the corresponding trusted team training archives). Do not publish weights, raw imagery, personal data, or database contents without authorization.

| Artifact | Expected path / archive provenance | Access / SHA-256 |
|---|---|---|
| Detector | models/detection/yolov8s_refined_best.pt; improved_v2_v4_30-001.zip → improved_v2_v4_30/yolov8s/fit/weights/best.pt | Team to supply authorized link and verified hash |
| Classifier | models/classification/mobilenet_v2_best.pth; baseline_v1_768_cls_v2_fresh.zip → baseline_v1_768_cls_v2_fresh/mobilenet_v2/best.pth | Team to supply authorized link and verified hash |
| Detection V4 | data/detection/processed/dataset_split_one_class_v4 | Team to supply authorized dataset link |
| Classification V2 augmented | data/classification/processed/dataset_classification_augmented_v2 | Team to supply authorized dataset link |
| Ground Truth/evaluation | data/Ground Truth video MP4; exported CSV/JSON and galleries | Team to supply verified labels and evidence |

The two named archives are documented in [model setup](V4_MODEL_SWITCH.md). Prefer distributing the selected model files rather than multi-gigabyte training archives if the recipient only needs to run the product.

From the project root in Windows PowerShell:

```powershell
Get-FileHash models/detection/yolov8s_refined_best.pt -Algorithm SHA256
Get-FileHash models/classification/mobilenet_v2_best.pth -Algorithm SHA256
```

The local installer manifest models/selected_v4_web_009.json contains checkpoint metadata if installed using the project script. Compare these hashes with the execution record for each evaluated job. Links and hashes above are deliberately not invented. Verify access from the evaluator account before submission. A private GitHub repository also requires evaluator access.
