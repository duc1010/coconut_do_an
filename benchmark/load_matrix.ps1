param([string]$BaseUrl="http://127.0.0.1:8000",[string]$Users="1,5,10,20,50",[string]$Duration="60s",[switch]$ValidateOnly)
$ErrorActionPreference="Stop"
# powershell.exe -File can concatenate unquoted array arguments. Parse a quoted CSV string and bound the load before launching Locust.
$Levels = @($Users.Split(",") | ForEach-Object {
    $value = $_.Trim()
    if ($value -notmatch "^[0-9]{1,3}$" -or [int]$value -lt 1 -or [int]$value -gt 100) { throw "Users must be comma-separated integers from 1 to 100. Quote the list." }
    [int]$value
})
if ($Levels.Count -lt 1 -or $Levels.Count -gt 10 -or @($Levels | Select-Object -Unique).Count -ne $Levels.Count) { throw "Provide 1 to 10 distinct load levels" }
Write-Host ("Load levels: " + ($Levels -join ", "))
if ($ValidateOnly) { return }
Set-Location (Split-Path -Parent $PSScriptRoot)
$Python=Join-Path (Get-Location) ".venv\Scripts\python.exe"
$Out=Join-Path (Get-Location) ("outputs\benchmark\load_"+(Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType Directory -Path $Out -Force | Out-Null
$Health=Invoke-RestMethod "$BaseUrl/health"
$Health | ConvertTo-Json | Set-Content "$Out\health.json"
Invoke-RestMethod "$BaseUrl/api/model-profile" | ConvertTo-Json -Depth 20 | Set-Content "$Out\profile.json"
if (-not $Health.worker_online) { throw "Worker is offline" }
foreach ($n in $Levels) {
    & $Python -m locust -f benchmark/locustfile.py --host $BaseUrl --headless -u $n -r ([Math]::Max(1,[Math]::Min(10,$n))) -t $Duration --csv "$Out\users_$n" --html "$Out\users_$n.html" --only-summary
    $code=$LASTEXITCODE
    "exit_code=$code" | Set-Content "$Out\users_$n.exit.txt"
    if ($code -ne 0) { Write-Warning "Locust reported failures at $n users; inspect saved evidence" }
}
Write-Host "Results: $Out (read-only API traffic, not GPU inference capacity)"
