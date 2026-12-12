# CoconutVision — UAV coconut analysis

Capstone project: Multi-Stage Deep Learning Framework for Coconut Palm Detection and Yield Estimation from UAV Imagery.

The official product is **V4, profile v4-web-010**, on the main branch. It processes recorded MP4 video and estimates distinct visible coconut fruits and flower structures. It is not a validated biological-yield forecasting system.

| Component | Final configuration |
|---|---|
| Detector | YOLOv8s Refined, 768 × 768, confidence 0.35, NMS IoU 0.40 |
| Classifier | MobileNetV2 (MobilePaper), 768 × 768, mature/young/flower |
| Tracking | DeepSORT with V4 stability and foreground checks |
| Global Re-ID | 512-dimensional classifier embedding, appearance and deep thresholds 0.75 (experimental) |
| Deployment | React/Vite, FastAPI, PostgreSQL, single GPU worker, Prometheus, Grafana |
| Precision | FP32 default; detector FP16 benchmark is optional |

Brown coconut detections/tracks are no longer rejected solely for brown color, and final classification is not overridden by the historical brown-color conflict rule. Other foreground checks remain active. Historical v4-web-003 through 009 profiles retain their original color filtering for reproducibility. Results from earlier revisions must not be attributed to 010 without retesting.

## 1. Prerequisites and checkpoints

Windows with Docker Desktop (Linux containers/WSL2), compatible NVIDIA GPU/driver, and sufficient disk space. For native tools use Python 3.11 with the compatible AI environment, Node.js 22 and FFmpeg.

Place the two exact authorized checkpoints at:

- `models/detection/yolov8s_refined_best.pt`
- `models/classification/mobilenet_v2_best.pth`

They are not tracked in Git. See [artifact handover](docs/ARTIFACT_HANDOVER.md) and [checkpoint setup and provenance](docs/V4_MODEL_SWITCH.md). Obtain files from the project team; do not substitute older checkpoints or arbitrary pretrained weights. No training dataset is needed to run inference.

## 2. Run locally

From repository root, for a new compatible GPU image set:

```powershell
docker compose --parallel 1 -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml build
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml -f compose.model-update.yaml up -d --no-build
```

On an existing compatible local installation, skip the build. The last override bind-mounts current source and configuration. Use the same four files when checking or stopping the local stack. Wait for Docker Desktop engine and worker readiness.

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/api/model-profile | ConvertTo-Json -Depth 10
```

Open [CoconutVision](http://localhost:5173), [API docs](http://localhost:8000/docs), [Prometheus](http://localhost:9090) or [Grafana](http://localhost:3000). Verify worker_online and database connected; submit a real MP4. Stop without deleting outputs or the database:

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml -f compose.model-update.yaml stop
```

See [deployment guide](WEB_LOCAL_DEPLOYMENT.md) for requirements, native fallback and limitations. Do not run native and Docker workers together. Local trusted scope only.

## 3. Repository structure

| Location | Purpose |
|---|---|
| src/, scripts/pipeline/, configs/ | AI modules, pipeline implementations and configuration |
| web_backend/, fontend/ | FastAPI API/worker and React frontend (existing path spelling retained) |
| compose*.yaml, monitoring/ | Container services and observability |
| benchmark/, tests/, .github/ | Evaluation, automated tests, CI and manual CD workflows |
| research/ | Isolated training and B1–B13 preprocessing source snapshots |
| docs/, legacy/ | Current documentation and historical material |

See [research source index](research/README.md), [dataset layout](data/README.md), and [V4 tracking design](docs/V4_STABLE_TRACKING.md).

## 4. Evaluation

```powershell
python -m pip install -r requirements-evaluation.txt
python benchmark/ground_truth_web_batch.py --list
python benchmark/ground_truth_web_batch.py --compact-history --include-gallery
```

Uses the running Web API and saves results alongside the original input; preserves Web History and gallery. See [batch guide](docs/GROUND_TRUTH_WEB_BATCH.md) and [measured evidence](docs/REVIEW3_MEASURED_RESULTS.md). Counts derived from folder names must be verified independently; review-only clips are excluded from aggregate MAE/RMSE.

## 5. Verification and limitations

[Integration CI](https://github.com/duc1010/coconut_do_an/actions/workflows/web-local-ci.yml) runs on main. Local GPU inference was exercised by the team; full GPU image builds and model accuracy require host/data validation. Registry publishing and CD remain manually dispatched on the V4 development branch and have not been validated end to end. Models, datasets, generated outputs and local databases are supplied separately. See [evidence register](docs/TASK3_EVIDENCE.md). Known limitations include background false positives, occlusion, ID fragmentation and uncalibrated yield assumptions. Historical experiments are not final-model metrics.
