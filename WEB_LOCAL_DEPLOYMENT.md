> Historical deployment guide for the original web branch. For the official V4 configuration and current setup, use [V4 model setup](docs/V4_MODEL_SWITCH.md) and [final evidence register](docs/REVIEW3_MEASURED_RESULTS.md). Do not use historical model settings as final report specifications.

> V4 update (v4-web-010): new jobs retain brown coconut detections and tracks and do not apply the historical brown-color classification override. Other filters and weights remain unchanged. Prior revision results require separate validation.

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


## Offline harvest forecast, video and storage
The web forecast method harvest-planning-v1 is a scenario, not a validated yield model: 1–2 months = Mature, 3–4 = Young, 5–6 = detected flower structures × 7. The factor and time windows are project assumptions requiring source/field validation; do not claim exact yield or calibrated error bounds. A flower structure is assumed to be one inflorescence. Observed fruit count and original yield_summary remain unchanged. New jobs save harvest_forecast.json/csv in final_results; old jobs display a retrospective calculation without rewriting the original output. Gallery shows member evidence and class colors. Storage is measured on demand for registered jobs. Delete requires explicit confirmation, only completed/failed jobs, and removes the selected job's media/reviews/annotations; back up first. No global deletion.
Worker encodes a separate H.264 MP4 after offline inference. FFmpeg logs saved in final_results; Windows WinGet lookup and COCONUT_FFMPEG override supported. To repair playback for an already completed web job without AI inference: python -m web_backend.video --job web_JOB_ID (then refresh). Do not run while deleting that job. No live camera or streaming inference.


## One-click native Windows launcher
Stop the three manually started terminals first, and do not use the launcher while Docker is running. Ensure all jobs have finished. Double-click start_web.bat (requires installed web dependencies, Node.js and npm ci). It starts backend, worker and Vite using the existing .venv, checks HTTP and opens the browser. check_web.bat checks managed processes and HTTP/worker status. stop_web.bat stops only launcher-managed processes and refuses active jobs. Logs and process records are in outputs/web/launcher. The launcher has not been executed on Windows in CI; verify locally. It does not install new software, delete history, or kill unrelated processes.

## Task 3 evidence and experimental FP16
See docs/TASK3_EVIDENCE.md. FP16 is opt-in only for detector benchmark; Web remains FP32. Use actual GPU runs and GT, load_matrix.ps1 and participant survey templates. Manual registry workflow is configured but not executed; check package visibility and permission before publishing. Registry publication and local CD are separate workflows; actual server deployment must be validated.
