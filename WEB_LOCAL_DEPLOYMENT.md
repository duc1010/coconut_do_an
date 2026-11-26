# CoconutVision — local deployment

Branch feature/web-local-deployment. Original UI and V3 branches preserved. Detection 768, classification 224, Re-ID 0.90. Bunch-context optional. MP4 only. Trusted local single-user scope.

## Native Windows, existing working AI .venv
Keep models/detection/yolov8s_best.pt and models/classification/resnet101best.pth. Node.js 22 and FFmpeg on PATH recommended. Three terminals:
~~~powershell
python -m pip install -r web_backend/requirements.txt
python -m uvicorn web_backend.app:app --host 127.0.0.1 --port 8000
~~~
~~~powershell
python -m web_backend.worker
~~~
~~~powershell
cd fontend/coconut-frontend
npm ci
npm run dev
~~~
Open http://localhost:5173. API docs http://127.0.0.1:8000/docs. SQLite at outputs/web/web.db. Only one worker. Do not run native and Docker workers simultaneously on the same outputs. FFmpeg unavailable: use frame viewer/download if original codec fails browser playback.

## Docker GPU / PostgreSQL
Docker Desktop with WSL2 and NVIDIA GPU support; model files in models/. Set POSTGRES_PASSWORD and GRAFANA_PASSWORD using local secrets (URL-safe alphanumeric DB password).
~~~powershell
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
docker compose ps
docker compose logs -f worker
~~~
CPU fallback docker compose up -d --build. UI 5173, API 8000, Prometheus 9090, Grafana 3000 (admin, configured password). Loopback ports. PostgreSQL named volume and outputs bind mount. Never down -v unless deleting database intentionally.

## Architecture
React → FastAPI → SQLAlchemy SQLite dev/PostgreSQL Docker → single worker → V3. Job statuses and stages are actual; not fabricated progress percentages. Input outputs/web/uploads/job/input.mp4; results outputs/pipeline_v3/job. DB stores jobs, reviews and annotations; media and CSV/JSON remain on disk. GT saved separately; YOLO class 0 detection export. GPU telemetry via nvidia-smi when available; device-wide VRAM, not exact process allocation. /metrics for monitoring.

## Tests and CD
~~~powershell
python -m pip install httpx
python -m unittest discover -s tests -p test_web_api.py -v
python -m unittest discover -s tests -p test_v3_offline.py -v
~~~
CI tests API and V3, builds frontend and API/frontend Docker images, validates compose. GPU worker build and real inference require host validation. Manual CD requires trusted Windows self-hosted runner labeled coconut-local, repository variable COCONUT_DEPLOY_ROOT pointing to persistent checkout with models/outputs, Docker running, dispatch approved branch after CI passes. Never run untrusted code on that runner. No CD execution until configured.

## Benchmarks
~~~powershell
python -m pip install locust
locust -f benchmark/locustfile.py --host http://127.0.0.1:8000
python benchmark/collect_runs.py --runs outputs/pipeline_v3/web_JOB_ID
~~~
Complete benchmark/UAT.md using measured evidence. FP16/TensorRT, ground-truth metrics and real UAT remain pending.

## Limits
No login, public access, cancellation/retry endpoint, automatic deletion or storage quota. Failed job requires new upload. Interrupted job marked failed on worker restart. Default upload max 500 MB; frame list loaded as one JSON. Do not expose network without security review. No claim all teacher requirements are satisfied until actual GPU, load, stress, optimization, UAT and CD evidence exists.


## Model configuration and historical provenance
Edit configs/pipeline/web_model.yaml for future jobs; bump pipeline.revision when changing settings. New jobs freeze validated settings in outputs/web/uploads/<job>/model_profile.json; the web form overrides only detection confidence and Bunch Context enabled. The Worker reads that frozen profile, not the latest YAML. It fingerprints model file bytes and pipeline Python source before inference, and rechecks them after inference; do not replace model files or edit running code during jobs. Hashes identify bytes, not quality. Weights are NOT copied into each job: use unique versioned checkpoint filenames and retain them if reproducibility is required. Jobs queued before this upgrade have no frozen profile and are explicitly marked legacy_queue_execution if processed. Historical completed jobs read existing pipeline_settings.json where available; missing metadata remains unknown. No database schema change. History and result pages show model revision, settings and available execution fingerprints. Docker rebuild backend and worker after YAML edits. Native new jobs read YAML on submission; refresh UI after changes. Classifier still requires a compatible ResNet101 state dict with the original 3 classes; detector must be compatible with Ultralytics and class 0. New architectures or pipeline version need adapter changes. Bunch context weight defaults to .45 and is capped at .5; individual weight = 1 - context_weight. No algorithm default changed.
