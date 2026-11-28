# CoconutVision — UAV coconut analysis

Multi-stage computer vision for offline coconut fruit/flower detection, tracking, classification, Re-ID and approximate harvest planning. See [Task 3 evidence register](docs/TASK3_EVIDENCE.md).

## Native Windows
Install AI dependencies according to requirements.txt in a compatible CUDA/Python environment, then web_backend/requirements.txt. Place compatible model checkpoints at paths in configs/pipeline/web_model.yaml. Install Node.js and FFmpeg; run npm ci in fontend/coconut-frontend. Start start_web.bat, check check_web.bat, stop stop_web.bat. UI http://127.0.0.1:5173; API docs http://127.0.0.1:8000/docs.

## Containers
With Docker and NVIDIA GPU support, model files available, and local secrets configured, run:
```powershell
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml up -d --build
```
See [deployment guide](WEB_LOCAL_DEPLOYMENT.md), [lightweight GPU guide](docs/DOCKER_LIGHTWEIGHT.md) and [Task 3 runbook](docs/TASK3_RUNBOOK_V4.md) for details. Only local trusted scope; SQLite native and PostgreSQL Docker are separate databases. Do not delete outputs or volumes.

## Reproducibility
configs/pipeline/web_model.yaml freezes web parameters per submitted job. Retain versioned checkpoints, independent ground truth, processed datasets and hashes. Benchmark and testing commands: [Task 3 evidence register](docs/TASK3_EVIDENCE.md). Artifact URLs must be supplied by project owners. All predictions are estimates; not validated biological yield.
