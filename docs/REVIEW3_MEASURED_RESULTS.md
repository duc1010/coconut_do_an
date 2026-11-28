# Review 3 — measured evidence and release freeze
Date: 28 November 2026 (Vietnam local time). Tested source revision: `3bb935e94870fcf684eaa693eb144f84db4e328e`. Pipeline profile: v4-web-008. This is an evidence summary transcribed from operator-provided terminal logs and screenshots, not a fresh independent run. Original local evidence remains authoritative; verify files before submission. No AI changes in this documentation update.

## Architecture and deployment
Six local Docker services: React frontend, FastAPI backend, PostgreSQL, CUDA AI worker, Prometheus, Grafana. Worker serially claims DB jobs. Recorded MP4 -> frame extraction -> YOLOv8s detection (768) -> DeepSORT tracking and motion/foreground checks -> bbox smoothing -> crop selection -> ResNet101 classification (768) -> track voting -> global Re-ID -> inventory and annotated video. Profile uses detection confidence .35, IoU .40, detector batch 4, classifier batch 1 and Re-ID thresholds .75 (see V4 technical notes); thresholds are experimental, not calibrated probabilities. The system estimates visible fruit/flower structures, not validated whole-tree biological yield.

## Measured detector precision experiment
Windows native virtual environment, RTX 3050 Ti Laptop GPU, test3.mp4, 216 frames, 3 trials per precision, alternating order. Only detector precision changed; tracker/classifier unchanged. Docker worker stopped during test and restarted after. Source: outputs/benchmark/precision/20261128_124104_735842.

| Metric | FP32 | FP16 | Change vs FP32 |
|---|---:|---:|---:|
| Pipeline duration (s) | 113.28 | 111.06 | -1.96% |
| Wall duration (s) | 118.99 | 115.26 | -3.14% |
| Pipeline FPS (mean of run FPS) | 1.909 | 1.945 | 1.87% |
| Detection + tracking (s) | 42.35 | 40.30 | -4.83% |
| Classification (s) | 29.98 | 30.00 | 0.10% |
| Peak process-tree RSS (MiB) | 1931.87 | 2136.17 | 10.58% |
| Peak device VRAM (MiB) | 668.00 | 722.00 | 8.08% |

| Output count | FP32 (each trial) | FP16 (each trial) |
|---|---:|---:|
| Mature | 3 | 4 |
| Young | 5 | 5 |
| Flower | 1 | 1 |
| Uncertain | 0 | 0 |

FP16 reduces average pipeline duration slightly, while sampled RAM and VRAM increase and one extra mature ID appears. Keep FP32 as the proposed demo default pending independent accuracy evidence. Device-wide sampled VRAM includes baseline memory; not allocator peak. One clip and three repeats do not establish general speedup or accuracy. No Ground Truth supplied; MAE and F1 unavailable. No TensorRT/ONNX/INT8 claim.

## API load experiment
Docker V4 localhost; Locust read-only endpoints, nominal 60 seconds per level. Source: outputs/benchmark/load_20261128_191730/*_stats.csv.

| Users | Requests | Failures | Mean ms | P95 ms | Requests/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 0 | 197.46 | 650 | 0.70 |
| 5 | 214 | 0 | 160.84 | 380 | 3.61 |
| 10 | 429 | 0 | 136.46 | 310 | 7.23 |
| 20 | 837 | 0 | 160.90 | 340 | 14.07 |
| 50 | 1917 | 0 | 231.66 | 450 | 32.22 |

3,437 requests, zero observed failures. P95 at 1 user exceeds proposed 500 ms target, others meet it. Maximum tested load is 50 virtual users, not proven maximum capacity and not concurrent GPU inference. Stress-to-failure not executed. Invalid prior run with concatenated user argument is excluded.

Concurrent upload: operator-reported 2/2 accepted and completed, zero upload failures; source outputs/benchmark/upload_20261128_120351_724013. Single GPU worker, serial inference; verify original summary and timestamps for submission.

## Monitoring
Prometheus target http://backend:8000/metrics reported UP; /health returned ok, database connected, worker_online true. Grafana screenshots showed 12 completed and 1 failed job, approximate P95 20–175 ms, API-reported CPU 0.2–1.5%, RAM 1.1–1.3 GiB, worker RSS 72.1 MiB and GPU idle (0%, 73 MiB VRAM at selected timestamp). These are screenshot observations at light load, not inference peaks; benchmark above is separate. Source outputs/benchmark/docker_evidence_20261128_115451_756956 and operator screenshots. Logging implemented and captured; full logs not independently inspected.

## CI/CD status (do not report full deployment success)
- [CI passed on tested commit](https://github.com/duc1010/coconut_do_an/actions/runs/46143793247).
- Local Docker build, startup, GPU availability, health and real video inference verified by operator.
- Self-hosted Windows runner coconut-local registered and observed Idle; COCONUT_DEPLOY_ROOT configured.
- [Registry run #4](https://github.com/duc1010/coconut_do_an/actions/runs/46164292733): initial push denied, retry failed on hosted runner with No space left on device. Private package existence is not proof all three images published. Registry and CD acceptance deferred by team decision. Workflows retained. Do not claim registry release or automatic CD successfully completed.
- Current demo uses already-built local images. Do not rebuild merely for documentation.

## Pipeline evolution — implementation comparison, not measured accuracy ranking

| Version | Source | Main change / motivation |
|---|---|---|
| V1 | main, run_v1.py | Detection through tracking, crops, classification and local voting; repeated local IDs can cause double counting. |
| V2 | feature/coconut-final-pipeline, run_coconut_final.py | Automated global Re-ID and inventory, fast crop extraction, result video; addresses reappearance and duplicate counting. |
| V3 | feature/pipeline-v3-offline, run_v3_offline.py | Offline frame extraction, local bbox smoothing and short-gap interpolation, crop selection, global gallery, optional bunch context; improves evidence and temporal rendering design. Defaults detector 768/classifier 224. |
| V4 | feature/pipeline-v4-stable-tracking | Both models 768 in current profile; camera-motion compensation, evidence-gated association and scene revisits, automatic foreground/color/size/sharpness filters, short-gap recovery. Addresses false positives, fragmented tracks, false merges and farmer-facing manual ROI burden. |

See [V4 stable tracking](V4_STABLE_TRACKING.md) for exact revision history and known limitations. V4 heuristics do not prove target-tree ownership or eliminate fallen fruit/background. Lowering Re-ID thresholds can increase false merges. Compare all versions against identical independently annotated videos; document differing model inputs/checkpoints if comparing historical full systems. No unsupported accuracy improvement percentage.

## Remaining report evidence (not yet measured)
- Independent counts: benchmark/ground_truth_counts_template.csv. For each test video, count distinct visible on-target objects by stage; do not count same fruit twice or use predicted totals as labels. Record uncertain/occluded scope separately. Compare versions using per-class absolute error and MAE across videos.
- Detection: benchmark/ground_truth_frames_template.csv and detection_eval.py for labeled-frame F1 at IoU .5 (not mAP); classification F1 and Re-ID/IDF1 require separate appropriate ground truth.
- Six-model metrics: original training run logs, split, seed, checkpoint epoch and metric definitions; do not mix detection mAP and classification accuracy. Numerical ranking unavailable in this document until original runs inspected.
- UAT: benchmark/UAT.md and uat_responses_template.csv; actual independent users, anonymous feedback and CSAT, no invented scores.
- Handover: confirm authorized checkpoint/dataset links and hashes, final report/slides/demo. Teacher's original checklist not re-opened for this documentation update.

## Suggested team handover
Lead: deployment evidence and final integration; Khang: independent video labels and version comparison; Minh: real UAT and demo; group: review report. Proposed assignments, subject to team approval.
