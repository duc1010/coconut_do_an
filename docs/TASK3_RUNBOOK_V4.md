# Task 3 V4 — evidence runbook
Official release v4-web-009: YOLOv8s Refined and MobileNetV2 (both models 768; both Re-ID thresholds .75). Use new model-specific measurements for the final report. Registry/CD deferred; do not rerun solely for the report. Evidence checklist (verify against the original teacher rubric): 1.4/1.5 optimization and benchmarks, 2.1 CI/CD, 2.2 Docker, 2.3 monitoring, 3.1 tests, 3.2 load/stress, 3.3 UAT, 6.1/6.3 reproducibility and artifacts.

## Step 1: Monitoring (while one genuine video is processing)
Open http://localhost:9090/targets and http://localhost:3000/d/coconut-local (login locally); screenshot CPU/RAM/GPU/VRAM/HTTP latency with real traffic. Run:
```powershell
python benchmark/docker_evidence.py --seconds 90
```
Outputs/benchmark/docker_evidence_* contains timestamps, target health, metrics, image/container status and logs. No screenshots are fabricated. If GPU data is absent report unsupported/missing telemetry, not zero. Local logs may contain filenames; review before sharing.

## Step 2: Load tests
```powershell
python -m pip install locust requests
powershell -ExecutionPolicy Bypass -File benchmark/load_matrix.ps1 -Users '1,5,10,20,50'
python benchmark/concurrent_upload.py --video data/videos/test3.mp4 --users 2
```
Run sequentially, check free disk, use a short clip (<50 MiB). Read-only load is separate from GPU queue test. Suggested acceptance targets before running: p95 <=500 ms and error rate <1% for read-only API. Report maximum tested load, not proven capacity. For stress test increase users in bounded steps (e.g. 75,100) only if previous run passes and resources allow. Concurrent upload measures two actual requests and serial job completion, not simultaneous GPU inference. Jobs retained.

## Step 3: Precision benchmark
Stop active Web jobs first; then stop worker to avoid contention. Use an existing short independently labeled video. Both detector precision modes use same model/profile/inputs, alternating order, classifier unchanged. On Windows native venv:
```powershell
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml -f compose.model-update.yaml stop worker
python benchmark/precision_compare.py --video data/videos/test3.mp4 --repeats 3 --compact
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml -f compose.model-update.yaml up -d --no-build worker
```
If native runtime differs from Docker, label results as native. Compact deletes only generated images/videos of new successful benchmark runs, retaining numerical evidence; omit it if media needed. Supply independent counts via --ground-truth and run detection_eval.py --runs <runs.csv> --gt <frames.csv>. F1 at IoU .5 and configured raw detector confidence, not mAP or end-to-end accuracy. See the measured detector-only FP16 results in REVIEW3_MEASURED_RESULTS.md. Report device-wide VRAM sampled, not exact allocated tensor memory.

## Step 4: CI/CD
CI must pass at release commit. On private GitHub repository Actions manually dispatch Publish approved private release images on V4 branch; confirm package permissions/private visibility before sharing, then inspect successful logs and three commit-tagged GHCR images. No dataset or model is included in images. Large worker may hit hosted-runner disk limits; inspect log if so. Configure a trusted Windows self-hosted runner with label coconut-local and repository variable COCONUT_DEPLOY_ROOT pointing to persistent prepared checkout (checkpoint files, Docker Desktop, PowerShell). Ensure no active jobs or new submissions, dispatch Deploy approved local release on same exact commit. It requires successful publication, pulls commit tags, preserves database/output mounts and validates worker heartbeat. Local server demo only; no public production claim. Do not execute workflow on untrusted pull requests. The checkout becomes detached at release SHA by design; use git switch feature/pipeline-v4-stable-tracking for further work. Do not delete database volumes. Main contains the final product and triggers CI automatically. Registry publishing and deployment remain manual and restricted to the V4 development branch; neither completed acceptance nor automatic deployment is claimed.

## Step 5: UAT and handover
Use benchmark/UAT.md and anonymous real responses; run score_uat.py. Have actual users or experts execute five tasks, record CSAT 1–5, comments and failures. No invented responses. Add authorized links and SHA-256 for both checkpoint files and processed dataset ZIPs to artifact manifest; verify access from teammate account. Use Swagger /docs. Prepare final report and actual 3–5-minute video.

Load matrix accepts a quoted comma-separated list or no `-Users` argument. Levels above 100 and malformed/concatenated arguments are rejected before traffic starts. The November 28 accidental `15102050` target is not a valid capacity result; preserve its logs separately.
