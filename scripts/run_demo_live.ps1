param(
    [int]$N = 20,
    [switch]$NoWait,
    [switch]$Cleanup
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

# Nạp .env (KEY=VALUE); credential CVAT LOCAL: CVAT_LOCAL_TOKEN hoặc CVAT_LOCAL_USER + CVAT_LOCAL_PASSWORD
if (Test-Path ".env") {
    Get-Content ".env" | ForEach-Object {
        if ($_ -match '^\s*([^#=\s][^=]*)=(.*)$') {
            [Environment]::SetEnvironmentVariable($Matches[1].Trim(), $Matches[2].Trim(), "Process")
        }
    }
}

try {
    $r = Invoke-WebRequest -Uri "http://localhost:8080/api/server/about" -UseBasicParsing -TimeoutSec 5
} catch {
    if (-not $_.Exception.Response) {
        Write-Host "CVAT local (http://localhost:8080) chưa chạy. Bật docker CVAT trước." -ForegroundColor Red
        exit 2
    }
}

$liveArgs = @("-X", "utf8", "-m", "release_control.cli_live", "live", "--n", "$N")
if ($NoWait) { $liveArgs += "--no-wait" }
python @liveArgs
$code = $LASTEXITCODE

if ($Cleanup) {
    python -X utf8 -m release_control.cli_live cleanup
}
exit $code
