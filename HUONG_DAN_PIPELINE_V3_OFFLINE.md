# Coconut Pipeline V3 – Offline frame-based processing

This branch starts from V2 commit `7726115`. V1 and V2 modules are not changed.
V3 is a pipeline version, not a dataset version. Official recognition datasets remain Detection V4 and Classification V2.

## Run (Windows PowerShell)

Use the original project directory and its working .venv; do not reinstall training dependencies unnecessarily.

```powershell
python -m scripts.pipeline.run_v3_offline --video "data/videos/test_uav.mp4" --run-name v3_smoke --max-frames 120
python -m scripts.pipeline.run_v3_offline --video "data/videos/test_uav.mp4" --run-name v3_full
```

Use a NEW run name each time. Default checkpoints are the same YOLOv8s and ResNet101 as V2. To override use --det-weights and --cls-weights (ResNet101 state dict compatible with CoconutClassifier), --cls-size for the checkpoint's inference input. Detection defaults to 768 × 768 (--det-size), classification defaults to 224 × 224 (--cls-size); YOLO uses rect=False for square inference. Crop export is 1080. Classification batch defaults to 2. Verify checkpoint training resolution before changing inference size. --device cpu or --device cuda; --detect-batch 4 by default. No changes to training datasets or checkpoints.

## Processing

1. Extract every decoded frame to JPEG 95, preserve one-based frame ID and nominal CFR timestamps. Save the frame manifest; quality screening on grayscale max side 640 (Laplacian <20, mean outside 30–225, clipping fraction >0.65). These thresholds are engineering defaults, not experimentally optimized. --no-quality-filter and --stride permit controlled ablation; default stride=1.
2. Batch YOLO only accepted frames; feed DeepSORT in original order, including empty updates on rejected frames, so max_age is in original frame units. Only confirmed actual observations enter tracks.csv.
3. Smooth boxes for visualization, constrained by local track identity and IoU; interpolate at most two missing frames with overlapping endpoints. These boxes are marked separately and never used for crop, Re-ID or counting.
4. Score raw observed crops by sharpness, size, exposure and clipping; select up to eight temporally distributed crops per ID. Crop geometry stays 1.2x square, RGB114 padding, 1080 export. Scores are proxies, not verified occlusion labels.
5. Reuse ResNet101, local voting and V2 automatic Global Re-ID / global voting. Default cosine similarity .90, minimum 3 observations and class confidence .60. This is an HSV/edge heuristic, not a probability of identical fruit.
6. Save a detection-only JPG and a final annotated JPG for every extracted frame, even rejected frames. Detection confidence is per box; final class confidence is global voting confidence. The frame CSV counts observed IDs in that frame only, not unique counts across the video. Interpolation does not contribute to observed counts. Rebuild output video from all extracted frames, with Global IDs and class labels, plus a distinct style for interpolations. Output is silent MP4 at nominal input FPS. For VFR input, nominal time may differ from original timestamps. No audio preservation.

## Output

outputs/pipeline_v3/<run-name>/ contains frames/, frame_manifest.csv, video_metadata.json, pipeline_settings.json, stage_times.json, run_status.json, tracking/detection_frames/ (one JPG per frame), tracking/detections.csv, tracking/tracks.csv, tracking/overlay_tracks.csv, crops/crop_quality.csv, crops/crop_index.csv, classification_predictions.csv, local voting (if observations), and final_results/ with annotated_frames/ (one JPG per frame), frame_results.csv (per-frame counts/paths), frame_objects.csv (rendered bbox coordinates, local/global IDs, class, observation type), CSV/JSON inventory, mapping, yield summary, MP4, processing summary and HTML. A zero-observation run is explicit and not evidence of zero physical fruit. Runs never overwrite an existing run name. Frame extraction can consume substantial disk space; retain manifests/results and archive/delete extracted JPEGs only after evaluation.

## Test

```powershell
python -m unittest discover -s tests -p "test_v3_offline.py" -v
```

Tests are synthetic and do not require trained models. Actual MP4/model integration and ground-truth counting are separate. V3 should be compared with V1 and V2 using identical input videos, weights, settings wherever possible. Test quality filtering and smoothing independently using --no-quality-filter and --smooth-strength 0 --interpolate-gap 0. Report ID fragmentation, count MAE, false merges/missed merges, bbox jitter and runtime/disk overhead. Filtering can miss valid observations; interpolation can be wrong. Do not claim improvement without measurements. Nominal planning windows follow V2 and the V3 design image (mature 1–2 months, young 3–4 months; flowers excluded); reconcile the written thesis if it uses different windows. No biological forecasting claim.

## Optional bunch-context maturity voting (experimental)

Add `--bunch-context` to a new run to enable. Default is OFF for the existing V3 baseline. This is a conservative spatial-temporal neighborhood heuristic, not physical bunch detection. The hypothesis is that fruits sharing a bunch often have similar development stage; nearby bunches may differ. Co-visible distinct Global IDs, normalized center distance, similar bbox size, persistence across >=5 frames, and mutually adjacent high-confidence anchors supply evidence. Conflicting nearby mature/young anchors veto propagation. Only low-confidence fruit candidates with sufficient crops can be assisted; flowers, confident predictions and insufficient-evidence IDs are preserved. Blend 55% individual probabilities and 45% anchor probabilities; the resulting score is not calibrated. Global IDs and Re-ID decisions are unchanged. The before-context inventory and yield files plus pair/audit CSVs are saved; compare with Ground Truth before claiming improvement. True bunch membership requires peduncle/bunch annotation or a validated bunch detector; thresholds are engineering defaults. Example: `python -m scripts.pipeline.run_v3_offline --video data/videos/test3.mp4 --run-name test3_context --bunch-context`.

## All Global ID evidence images

Each run exports `final_results/global_id_images/`: one representative crop per inventory ID (including singletons, flowers and uncertain IDs), selected by existing crop quality, and one representative per local track in `members/`. Open `ALL_GLOBAL_IDS.html` to inspect groups and `global_id_image_index.csv` for frame/track provenance. Missing source crops are explicitly reported. To export an existing V3 run without running any models: `python -m scripts.pipeline.export_global_id_images --run outputs/pipeline_v3/test3_v3_det768_cls224_full`. Export never overwrites an existing image folder. The representative crop is not a ground-truth identity label.
