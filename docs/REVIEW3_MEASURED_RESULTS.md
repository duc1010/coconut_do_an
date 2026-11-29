# Review 3 — final model configuration and evidence register

## Final system configuration
The selected detection model is YOLOv8s Refined, from `improved_v2_v4_30-001.zip` (`improved_v2_v4_30/yolov8s/fit/weights/best.pt`). The selected classification model is MobileNetV2, from `baseline_v1_768_cls_v2_fresh.zip` (`baseline_v1_768_cls_v2_fresh/mobilenet_v2/best.pth`). Both use 768 × 768 input. The official configuration is V4, profile v4-web-009, implemented at commit `40b964f8ed3e866e8d5ebb504373ab9839afc217`. The operator installed both checkpoints and shared completed inference screenshots. Exact checkpoint hashes and execution profile should be verified from the local manifest and job artifacts before submission.

Six local Docker services: React frontend, FastAPI backend, PostgreSQL, CUDA AI worker, Prometheus and Grafana. Recorded MP4 → frame extraction → YOLOv8s Refined detection → DeepSORT and motion/foreground checks → bbox smoothing → crop selection → MobileNetV2 classification → track voting → global Re-ID → inventory and annotated video. The MobileNetV2 training architecture uses adaptive max pooling and a 1280→256→512→3 head. The current Re-ID uses normalized 512-dimensional classifier features, HSV/edge similarity and spatial/temporal/scene checks. Default detector confidence 0.35, IoU 0.40, detector batch 4, classifier batch 1, Re-ID appearance/deep thresholds 0.75, interpolation gap 10 frames. Thresholds are experimental, not calibrated identity probabilities. Bunch context is disabled by default. The system estimates visible objects, not validated biological yield.

## Final-model quantitative evaluation — detector precision benchmark
Operator-provided terminal output, six successful runs of the selected profile v4-web-009 on test3.mp4 (216 frames). Native Windows Python environment, NVIDIA RTX 3050 Ti Laptop GPU (4 GB). Three repeats per detector precision in alternating order; classifier and tracker precision unchanged. Docker AI worker stopped during the test and restarted afterwards. Evidence: outputs/benchmark/precision/20261128_185829_908871 (runs.csv, summary.csv, environment.json, logs). Verify checkpoint and video hashes from environment.json before submission; raw local files have not been independently inspected.

| Repeat | FP32 pipeline (s) | FP16 pipeline (s) |
|---|---:|---:|
| 1 | 47.416 | 43.214 |
| 2 | 43.670 | 42.952 |
| 3 | 43.313 | 42.779 |

| Mean metric | FP32 | FP16 | Change vs FP32 |
|---|---:|---:|---:|
| Pipeline duration (s) | 44.80 | 42.98 | -4.06% |
| Wall time (s) | 49.50 | 46.35 | -6.37% |
| Pipeline FPS (mean of run FPS) | 4.830 | 5.025 | +4.06% |
| Detection and tracking (s) | 17.97 | 16.94 | -5.70% |
| Classification (s) | 10.25 | 9.95 | -2.93% |
| Peak sampled process-tree RSS (MiB) | 1639.98 | 1670.09 | +1.84% |
| Peak sampled device-wide VRAM (MiB) | 644 | 678 | +5.28% |

All six runs predicted 4 mature fruits, 3 young fruits, 0 flower structures and 1 uncertain ID. Count MAE unavailable because no independent ground truth was supplied. Identical aggregate counts do not establish identical identities, boxes or accuracy. FP16 improved measured average speed modestly while sampled memory increased; classification was not converted to FP16. VRAM includes other device allocations; it is not exact model tensor memory. One clip and three repeats per mode do not establish general performance. Retain FP32 as the deployed default pending broader accuracy validation; FP16 is an evaluated optional optimization, not a deployed change. No new model training required.

Model selection evidence from the six-model evaluation, independent detection/classification accuracy, Re-ID accuracy and count MAE remain pending. Do not reuse values from a different model configuration.

## Limitations — occlusion-induced track fragmentation
Operator-supplied screenshots show a partially visible coconut at frame 219 (Global ID G00004), no detector proposals at frame 271 (raw=0, accepted=0), and a visually similar reappearing fruit assigned G00005 in a later screenshot. The operator identifies these as the same physical fruit; the still images alone cannot independently establish identity or the exact rejected association gate. The failure is consistent with detection loss during occlusion followed by track fragmentation and unsuccessful global identity recovery. Fronds and petioles obstruct the object, reducing appearance evidence. Long gaps and viewpoint changes can defeat motion and appearance matching. Global Re-ID can compare non-overlapping tracklets; simultaneous visibility is not required, and co-visible distinct objects should not be merged. Failure to reconnect creates a risk of duplicate counting and yield overestimation. Do not render a fictitious box indefinitely when fully hidden.

Future work: evaluate long-gap re-association with multiple high-quality crops, camera/scene alignment and spatial context; consider fruit-specific metric learning and multi-view geometry if data permits. Retain overlap, ambiguity and class guards to avoid false merges. Quantify ID switches, fragmentation, missed merges, false merges, IDF1 and per-video count MAE with independently annotated physical identities. This is a limitation and proposed future work, not a completed fix.

## API load experiment
Infrastructure-only evidence collected during local system integration, not a benchmark of the selected model pair. Docker localhost; Locust read-only endpoints, nominal 60 seconds per level. Source: outputs/benchmark/load_20261128_191730/*_stats.csv.

| Users | Requests | Failures | Mean ms | P95 ms | Requests/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 0 | 197.46 | 650 | 0.70 |
| 5 | 214 | 0 | 160.84 | 380 | 3.61 |
| 10 | 429 | 0 | 136.46 | 310 | 7.23 |
| 20 | 837 | 0 | 160.90 | 340 | 14.07 |
| 50 | 1917 | 0 | 231.66 | 450 | 32.22 |

3,437 requests, zero observed failures. P95 at 1 user exceeds proposed 500 ms target, others meet it. Maximum tested load is 50 virtual users, not proven maximum capacity and not concurrent GPU inference. Stress-to-failure not executed. Invalid prior run with concatenated user argument is excluded.

Concurrent upload and serial queue handling were exercised during integration; verify the original upload logs if reporting this as an infrastructure test. Do not treat it as final-model processing performance.

## Monitoring
Prometheus target http://backend:8000/metrics reported UP; /health returned ok, database connected, worker_online true. Grafana dashboards displayed job, HTTP, CPU, RAM and GPU telemetry. Do not reuse historical resource values as final-model measurements. Source: infrastructure evidence and operator screenshots. Logging implemented and captured; full logs not independently inspected.

## CI/CD status (do not report full deployment success)
- [CI passed on main after V4 merge](https://github.com/duc1010/coconut_do_an/actions/runs/46274564976).
- [CI passed on selected-model implementation](https://github.com/duc1010/coconut_do_an/actions/runs/46176386790).
- Local Docker build, startup, GPU availability, health and real video inference verified by operator.
- Self-hosted Windows runner coconut-local registered and observed Idle; COCONUT_DEPLOY_ROOT configured.
- [Registry run #4](https://github.com/duc1010/coconut_do_an/actions/runs/46164292733): initial push denied, retry failed on hosted runner with No space left on device. Private package existence is not proof all three images published. Registry and CD acceptance deferred by team decision. Workflows retained. Do not claim registry release or automatic CD successfully completed.
- Current local deployment uses the compatible CUDA runtime and source overlay; registry publication and CD remain deferred.

## Pipeline evolution — implementation comparison, not measured accuracy ranking

| Version | Source | Main change / motivation |
|---|---|---|
| V1 | historical main commit 061cff4, run_v1.py | Detection through tracking, crops, classification and local voting; repeated local IDs can cause double counting. |
| V2 | feature/coconut-final-pipeline, run_coconut_final.py | Automated global Re-ID and inventory, fast crop extraction, result video; addresses reappearance and duplicate counting. |
| V3 | feature/pipeline-v3-offline, run_v3_offline.py | Offline frame extraction, local bbox smoothing and short-gap interpolation, crop selection, global gallery, optional bunch context; improves evidence and temporal rendering design. Historical implementation; compare under a controlled evaluation protocol. |
| V4 | main (merged from feature/pipeline-v4-stable-tracking) | Final YOLOv8s Refined + MobileNetV2 configuration, both 768; camera-motion compensation, evidence-gated association and scene revisits, automatic foreground/color/size/sharpness filters, short-gap recovery. Addresses false positives, fragmented tracks, false merges and farmer-facing manual ROI burden. |

See [V4 stable tracking](V4_STABLE_TRACKING.md) for exact revision history and known limitations. V4 heuristics do not prove target-tree ownership or eliminate fallen fruit/background. Lowering Re-ID thresholds can increase false merges. Compare all versions against identical independently annotated videos; document differing model inputs/checkpoints if comparing historical full systems. No unsupported accuracy improvement percentage.

## Remaining report evidence (not yet measured)
- Independent counts: benchmark/ground_truth_counts_template.csv. For each test video, count distinct visible on-target objects by stage; do not count same fruit twice or use predicted totals as labels. Record uncertain/occluded scope separately. Compare versions using per-class absolute error and MAE across videos.
- Detection: benchmark/ground_truth_frames_template.csv and detection_eval.py for labeled-frame F1 at IoU .5 (not mAP); classification F1 and Re-ID/IDF1 require separate appropriate ground truth.
- Six-model metrics: original training run logs, split, seed, checkpoint epoch and metric definitions; do not mix detection mAP and classification accuracy. Numerical ranking unavailable in this document until original runs inspected.
- UAT: benchmark/UAT.md and uat_responses_template.csv; actual independent users, anonymous feedback and CSAT, no invented scores.
- Handover: confirm authorized checkpoint/dataset links and hashes, final report/slides/demo. Verify against the original teacher checklist before submission.

## Suggested team handover
Lead: deployment evidence and final integration; Khang: independent video labels and version comparison; Minh: real UAT and demo; group: review report. Proposed assignments, subject to team approval.

## Preliminary Web count evaluation (operator-provided terminal excerpt)
Four jobs completed in the first Ground Truth batch before the disk safety floor stopped the run. These counts are user-reported folder reference labels, not independently annotated object identities. Raw local CSV and galleries have not been independently inspected. Do not extrapolate to all 15 videos.

| Video | Reference mature | Reference young | Predicted mature | Predicted young | Uncertain IDs |
|---|---:|---:|---:|---:|---:|
| 10mature2young | 10 | 2 | 10 | 4 | 8 |
| 15mature | 15 | 0 | 19 | 14 | 7 |
| 16mature 1young | 16 | 1 | 18 | 4 | 4 |
| 1mature | 1 | 0 | 10 | 5 | 6 |

All four reported zero flower structures. Later batch outputs must be verified from V4_batch_results.csv, V4_count_metrics.json, original videos and Global ID galleries before publishing aggregate metrics. The three 4mature_01–03 folders require independent count and duplicate-content review. The optional preview compaction is post-inference, preserves source MP4 and gallery, and does not change predictions.

## Background false positives — limitation and proposed future work
Operator screenshots show apparent leaf/background crops assigned mature or young coconut labels. This is consistent with detector false positives followed by closed-set three-class classification; high classifier confidence is not proof of object validity. Confirm each case using raw frames, detection boxes and gallery before assigning error causes. Proposed future work: mine difficult negative examples from a separate development set, annotate true coconut objects only (empty labels for verified background-only images), then fine-tune the existing detector while preserving its one-class task. Compare false positives, recall, F1/mAP and count error on independent held-out data. Never use evaluation videos for training and then report them as independent tests. No hard-negative fine-tuning has been performed or measured in this release.
