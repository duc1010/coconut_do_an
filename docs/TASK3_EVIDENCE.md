# Task 3 evidence register — CoconutVision
Scope: offline computer vision; streaming and RAG guardrails not applicable. This file is an evidence register, not a completion certificate.

| # | Requirement | Evidence / pending |
|---|---|---|
| 1 | UI/UX | Native web tested by team; retain actual screenshots and feedback/GT tests |
| 2 | Streaming | N/A (LLM/RAG only) |
| 3 | Optimization | Opt-in detector FP16 CLI; paired CUDA trials measured (see final evidence register) |
| 4 | Benchmark | benchmark/precision_compare.py; runs.csv, summary.csv, environment.json; add independent GT, detection AP/F1 and error analysis |
| 5 | RAG citations/guardrails | N/A |
| 6 | CI/CD | workflows; capture successful CI, private registry publication and actual approved deployment |
| 7 | Microservices | compose.yaml + compose.gpu.yaml; run and verify actual GPU/Postgres persistence |
| 8 | Monitoring/logging | Grafana/Prometheus config, job logs; screenshot real CPU/RAM/GPU/API latency |
| 9 | Unit/integration tests | CI test logs; V4 GPU smoke tested locally by operator; retain real full inference evidence |
| 10 | Load/stress | benchmark/load_matrix.ps1 and locustfile.py; report actual users, RPS, average/p95 latency and failure rate; read-only API scope |
| 11 | UAT | benchmark/UAT.md, anonymous actual responses and CSAT |
| 12 | Thesis | Final report: verify structure, page count and requirements against actual FPT template and teacher rubric |
| 13 | Citations/plagiarism | actual institutional plagiarism report and reference audit |
| 14 | Slides | Verify presentation length and slide requirements with teacher |
| 15 | Slide review | font >=18pt, units, limitations, rehearsals |
| 16 | Repository | README, WEB_LOCAL_DEPLOYMENT.md, configs, API docs, reproducibility instructions |
| 17 | Artifact storage | add accessible authorized dataset/checkpoint links and SHA-256; no upload of private data without permission |
| 18 | Demo | record actual 3–5 minute screen capture including upload, results, forecast, gallery, GT, feedback, history, monitoring |

## Official model selection
YOLOv8s Refined and MobileNetV2, both 768 × 768, profile v4-web-009. Use the exact checkpoint provenance documented in the final evidence register. Model-dependent benchmark results must be measured for this configuration.

## Architecture (actual design)
React/Vite -> FastAPI REST -> SQLAlchemy (SQLite native / PostgreSQL container). Worker claims queued jobs from DB; separate Python subprocess runs V4 offline (entrypoint run_v3_offline.py) and stores media/CSV/JSON on disk. Reviews table contains feedback and annotations; Job table holds status and timestamps. Per-job JSON stores frozen profile and hashes. Prometheus scrapes API /metrics; Grafana reads Prometheus; GPU samples are device-wide. No user accounts, no live-stream inference, no vector DB.

## Reproduce paired optimization experiment
Stop other GPU jobs first. Run from repo root:
```powershell
.\.venv\Scripts\python.exe benchmark/precision_compare.py --video data/videos/test3.mp4 --repeats 3
```
Same input/profile/checkpoint hashes, FP32 vs FP16 detector only; tracker/classifier unchanged. Output under outputs/benchmark/precision/<timestamp>. Each run also writes pipeline artifacts (large disk usage). Use --compact to retain CSV/JSON/logs while removing generated benchmark media only. Use independently labeled video count CSV with --ground-truth. Count MAE is not detection accuracy/F1; report independently measured detection and classification metrics. Final configuration and pending measurements are documented in [REVIEW3_MEASURED_RESULTS.md](REVIEW3_MEASURED_RESULTS.md). Use only measurements with the selected model hashes; no general speedup claimed. No automated change to Web default precision.

## Load testing
```powershell
.\.venv\Scripts\python.exe -m pip install locust
powershell -ExecutionPolicy Bypass -File benchmark/load_matrix.ps1
```
Run against local trusted environment only. Reports are HTML and CSV. Define acceptable average/p95 and failure rate before trial; report maximum tested load meeting the target, not theoretical capacity. This test measures read-only API, not concurrent GPU inference.

## Docker/monitoring
Do not run native and Docker simultaneously. Follow WEB_LOCAL_DEPLOYMENT.md; verify model files and Docker GPU support. Check compose ps, health endpoint and actual new inference; capture Grafana 3000 and Prometheus 9090. Native SQLite History is not migrated into Postgres automatically; retain outputs and DB. No fake data or estimated measured metrics.

## Demo checklist
Upload recorded MP4, show queued status, completed annotated video (or precomputed historical example clearly labeled), gallery, counts and approximate forecast, correction, feedback, persistent History, metrics. Record actual screen. Do not claim the seven-fruit planning assumption is validated without field/source evidence.

## Ground-truth detection F1
Copy benchmark/ground_truth_frames_template.csv and independently label all coconut objects on selected frames, one row per box in original pixel coordinates (1-based frame). For a fully labeled frame with no objects, include one row with four empty coordinates. Then run python benchmark/detection_eval.py --runs <precision runs.csv> --gt <labeled frames.csv>. It writes detection_f1.csv and prints pooled precision/recall/F1 at IoU 0.5, using detector predictions at the same configured confidence. It does not calculate mAP, classification F1, or Re-ID accuracy. Do not use uncorrected model output as ground truth.

V4 Task 3 procedure: [TASK3_RUNBOOK_V4.md](TASK3_RUNBOOK_V4.md). Final-model configuration, infrastructure evidence, occlusion limitations and deferred GHCR/CD status: [REVIEW3_MEASURED_RESULTS.md](REVIEW3_MEASURED_RESULTS.md). Independent accuracy benchmark and verified UAT remain pending. See the Ground Truth batch guide for count evaluation.
