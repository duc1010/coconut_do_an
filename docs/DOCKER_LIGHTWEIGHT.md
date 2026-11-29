# Lightweight GPU deployment (experimental)

Based on feature/web-local-deployment commit 1a39006. Existing backend, frontend,
database, model configuration, pipeline and bind mounts are unchanged.
The alternate worker uses Python slim and official PyTorch 2.5.1 / torchvision
0.20.1 CUDA 12.4 wheels rather than the PyTorch Conda runtime image.
All original dependency requirements are retained. CUDA libraries remain large.
Size reduction and prediction equivalence are not yet measured.

## Before building

Recover host disk space first (50 GB free is a planning target, not a guarantee).
Quit Docker Desktop and shut down WSL only when WSL work is stopped.
Do not reset Docker, delete VHDX files, or remove volumes. Check docker info and
docker system df -v after recovering the host. Stop any running native worker
before starting a Docker worker. Do not interrupt active jobs.

## GPU demo (PowerShell, repository root)

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml config --quiet
docker compose --parallel 1 -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml build backend worker frontend
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml up -d --no-build database backend worker frontend
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml ps
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml exec worker python -c "import torch; print(torch.__version__,torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.lightweight.yaml logs --tail 100 worker
docker image ls
docker system df -v
```

UI: http://127.0.0.1:5173. Existing PostgreSQL named volume and outputs/models
mounts are preserved. Prometheus and Grafana are not needed for the basic demo;
if they were already running, stop them explicitly when no monitoring is needed.
Include them for monitoring/evaluation requirements. They are not removed.

## Validation and rollback

Compare a complete inference job with the original worker on identical input,
weights and frozen configuration; compare counts, per-stage metrics, errors
and runtime. Python and transitive dependency changes can affect results.
Record image size and actual disk usage, including build cache. No build, GPU
test or equivalence test has been performed remotely.

When no jobs are active, switch back using the original compose.yaml +
compose.gpu.yaml command without the lightweight override. Preserve volumes.
Do not run two workers against the same outputs simultaneously.
