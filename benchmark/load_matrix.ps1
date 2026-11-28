param([string]$BaseUrl="http://127.0.0.1:8000",[int[]]$Users=@(1,5,10,20,50),[string]$Duration="60s")
$ErrorActionPreference="Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$Python=Join-Path (Get-Location) ".venv\Scripts\python.exe"
$Out=Join-Path (Get-Location) ("outputs\benchmark\load_"+(Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType Directory -Path $Out -Force | Out-Null
$Health=Invoke-RestMethod "$BaseUrl/health"
$Health | ConvertTo-Json | Set-Content "$Out\health.json"
Invoke-RestMethod "$BaseUrl/api/model-profile" | ConvertTo-Json -Depth 20 | Set-Content "$Out\profile.json"
if (-not $Health.worker_online) { throw "Worker is offline" }
foreach ($n in $Users) {
    & $Python -m locust -f benchmark/locustfile.py --host $BaseUrl --headless -u $n -r ([Math]::Max(1,[Math]::Min(10,$n))) -t $Duration --csv "$Out\users_$n" --html "$Out\users_$n.html" --only-summary
    "exit_code=$LASTEXITCODE" | Set-Content "$Out\users_$n.exit.txt"
}
Write-Host "Results: $Out (read-only API traffic, not GPU inference capacity)"
