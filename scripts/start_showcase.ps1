param([int]$Port = 8765, [switch]$SkipPreflight)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

if (-not $SkipPreflight) {
    & (Join-Path $PSScriptRoot "preflight_showcase.ps1") -Port $Port
    if ($LASTEXITCODE -ne 0) { Write-Host "Preflight khong dat, khong khoi dong." -ForegroundColor Red; exit $LASTEXITCODE }
}

# Chi co hieu luc trong tien trinh nay
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
$env:RC_READ_ONLY = "0"
if (Test-Path ".env") {
    Get-Content ".env" | ForEach-Object {
        if ($_ -match '^\s*([^#=\s][^=]*)=(.*)$') {
            $k = $Matches[1].Trim()
            if (-not [Environment]::GetEnvironmentVariable($k, "Process")) {
                [Environment]::SetEnvironmentVariable($k, $Matches[2].Trim().Trim('"').Trim("'"), "Process")
            }
        }
    }
}

Write-Host "Showcase: http://localhost:$Port/showcase" -ForegroundColor Cyan
python -X utf8 -m uvicorn release_control.dashboard.app:app --port $Port
exit $LASTEXITCODE
