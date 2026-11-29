param([Parameter(Mandatory=$true)][ValidateSet("start","stop","check")][string]$Action)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$State = Join-Path $Root "outputs\web\launcher"
New-Item -ItemType Directory -Path $State -Force | Out-Null
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Front = Join-Path $Root "fontend\coconut-frontend"
$Vite = Join-Path $Front "node_modules\vite\bin\vite.js"
$Names = @("backend","worker","frontend")

function Get-ManagedProcess([string]$Name) {
    $file = Join-Path $State "$Name.json"
    if (!(Test-Path $file)) { return $null }
    $record = Get-Content $file -Raw | ConvertFrom-Json
    $p = Get-Process -Id $record.pid -ErrorAction SilentlyContinue
    if ($p -and ($p.StartTime.ToUniversalTime().Ticks.ToString() -eq [string]$record.started)) { return $p }
    return $null
}

function Start-ServiceProcess([string]$Name,[string]$Executable,[string]$Arguments,[string]$Directory) {
    $old = Get-ManagedProcess $Name
    if ($old) { Write-Host "$Name already running (PID $($old.Id))"; return }
    $proc = Start-Process -FilePath $Executable -ArgumentList $Arguments -WorkingDirectory $Directory -WindowStyle Hidden -RedirectStandardOutput (Join-Path $State "$Name.stdout.log") -RedirectStandardError (Join-Path $State "$Name.stderr.log") -PassThru
    $proc.Refresh()
    if ($proc.HasExited) { throw "$Name exited. Check $State\$Name.stderr.log" }
    @{pid=$proc.Id;started=$proc.StartTime.ToUniversalTime().Ticks.ToString()} | ConvertTo-Json | Set-Content (Join-Path $State "$Name.json")
    Write-Host "$Name started (PID $($proc.Id))"
}

function Get-Health {
    try { return Invoke-RestMethod "http://127.0.0.1:8000/health" -TimeoutSec 3 } catch { return $null }
}
function Get-Frontend {
    try { return (Invoke-WebRequest "http://127.0.0.1:5173/" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { return $false }
}
function Show-Status {
    foreach ($name in $Names) {
        $p = Get-ManagedProcess $name
        if ($p) { Write-Host "$name managed PID $($p.Id)" } else { Write-Host "$name not started by launcher" }
    }
    $h=Get-Health
    if ($h) { Write-Host "API: OK | DB: $($h.database) | Worker online: $($h.worker_online)" } else { Write-Host "API: unavailable" }
    Write-Host "Frontend HTTP: $(Get-Frontend)"
    Write-Host "Logs: $State"
}

if ($Action -eq "check") { Show-Status; exit 0 }

if ($Action -eq "stop") {
    $worker=Get-ManagedProcess "worker"
    if ($worker) {
        try { $jobs=Invoke-RestMethod "http://127.0.0.1:8000/api/jobs?limit=500" -TimeoutSec 5 } catch { throw "Cannot verify job state. Keep worker running; inspect its log before stopping manually." }
        $metrics=Invoke-WebRequest "http://127.0.0.1:8000/metrics" -UseBasicParsing -TimeoutSec 5
        if (($jobs | Where-Object { $_.status -eq "running" -or $_.status -eq "queued" }) -or $metrics.Content -match 'coconut_jobs\{status="(running|queued)"\}\s+[1-9]') { throw "Queued/running jobs exist. Finish them before stopping." }
    }
    foreach ($name in @("frontend","worker","backend")) {
        $p=Get-ManagedProcess $name
        if ($p) { Stop-Process -Id $p.Id -ErrorAction Stop; Write-Host "$name stopped" }
        Remove-Item (Join-Path $State "$name.json") -ErrorAction SilentlyContinue
    }
    Write-Host "Only launcher-managed processes were stopped. Database and results are preserved."
    exit 0
}

# Explicit venv executable avoids PATH refresh issues.
$env:Path = [Environment]::GetEnvironmentVariable("Path","Machine")+";"+[Environment]::GetEnvironmentVariable("Path","User")+";"+$env:Path
if (!(Test-Path $Python)) { throw "Missing .venv Python: $Python" }
$Node = (Get-Command node.exe -ErrorAction Stop).Source
if (!(Test-Path $Vite)) { throw "Run npm.cmd ci in $Front first." }
foreach ($weights in @("models\detection\yolov8s_refined_best.pt","models\classification\mobilenet_v2_best.pth")) {
    # Model profiles can reference other compatible checkpoints; these are only the defaults.
    if (!(Test-Path (Join-Path $Root $weights))) { Write-Warning "Default checkpoint missing: $weights. Check web_model.yaml." }
}
if (!(Get-ManagedProcess "backend") -and (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue)) { throw "Port 8000 is in use. Stop the manually launched Backend first." }
if (!(Get-ManagedProcess "frontend") -and (Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue)) { throw "Port 5173 is in use. Stop the manually launched Frontend first." }
if (!(Get-ManagedProcess "worker") -and (Get-Health).worker_online) { throw "Another worker appears online. Stop it before using launcher." }
Start-ServiceProcess "backend" $Python "-m uvicorn web_backend.app:app --host 127.0.0.1 --port 8000" $Root
$h=$null
for ($i=0;$i -lt 30;$i++) { $h=Get-Health; if ($h) { break }; Start-Sleep -Seconds 1 }
if (!$h) { throw "Backend health check failed. See $State\backend.stderr.log" }
if (!(Get-ManagedProcess "worker") -and $h.worker_online) { throw "Worker heartbeat already present; stop the old worker and let its heartbeat expire before retrying." }
Start-ServiceProcess "worker" $Python "-m web_backend.worker" $Root
Start-ServiceProcess "frontend" $Node ('"'+$Vite+'" --host 127.0.0.1 --port 5173 --strictPort') $Front
for ($i=0;$i -lt 30;$i++) { if (Get-Frontend) { break }; Start-Sleep -Seconds 1 }
Show-Status
if (Get-Frontend) { Start-Process "http://127.0.0.1:5173/" } else { throw "Frontend unavailable. See $State\frontend.stderr.log" }
