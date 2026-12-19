# Preflight cho showcase. Chi in READY khi moi muc CRITICAL pass; exit != 0 neu khong. KHONG in token.
param([int]$Port = 8765)
$ErrorActionPreference = "Continue"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot
$rows = New-Object System.Collections.ArrayList
function Add-Row($name, $crit, $status, $note) {
    [void]$rows.Add([pscustomobject]@{ Check = $name; Level = $(if ($crit) { "CRITICAL" } else { "soft" }); Status = $status; Note = $note })
}

# .env -> bien tien trinh (khong in gia tri)
$envFile = Join-Path $ProjectRoot ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^\s*([^#=\s][^=]*)=(.*)$') {
            $v = $Matches[2].Trim().Trim('"').Trim("'")
            [Environment]::SetEnvironmentVariable($Matches[1].Trim(), $v, "Process")
        }
    }
}

# 1. Python deps
foreach ($m in @("fastapi", "uvicorn", "PIL", "ultralytics", "yaml")) {
    python -X utf8 -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$m') else 1)" 2>$null
    $ok = ($LASTEXITCODE -eq 0)
    Add-Row "py:$m" $true $(if ($ok) { "PASS" } else { "FAIL" }) $(if ($ok) { "import duoc" } else { "pip install thieu" })
}

# 2. CVAT local health + auth
$cvat = "http://localhost:8080"
$up = $false
try { $r = Invoke-WebRequest -Uri "$cvat/api/server/about" -UseBasicParsing -TimeoutSec 5; $up = ($r.StatusCode -eq 200) } catch {
    if ($_.Exception.Response) { $up = ([int]$_.Exception.Response.StatusCode -lt 500) }
}
Add-Row "cvat:health" $true $(if ($up) { "PASS" } else { "FAIL" }) "$cvat/api/server/about"
$tok = $env:CVAT_LOCAL_TOKEN
if (-not $tok) { Add-Row "cvat:auth" $true "FAIL" "thieu CVAT_LOCAL_TOKEN trong .env" }
elseif (-not $up) { Add-Row "cvat:auth" $true "FAIL" "CVAT chua chay" }
else {
    $code = 0
    try { $r = Invoke-WebRequest -Uri "$cvat/api/users/self" -Headers @{ Authorization = "Bearer $tok" } -UseBasicParsing -TimeoutSec 8; $code = [int]$r.StatusCode } catch {
        if ($_.Exception.Response) { $code = [int]$_.Exception.Response.StatusCode }
    }
    Add-Row "cvat:auth" $true $(if ($code -eq 200) { "PASS" } else { "FAIL" }) "Bearer HTTP $code"
}

# 3. Checkpoint, anh, manifest
$ckpt = Join-Path $ProjectRoot "..\..\cvat\models\checkpoints\yolo26n.pt"
Add-Row "yolo26n.pt" $true $(if (Test-Path $ckpt) { "PASS" } else { "FAIL" }) "learning\cvat\models\checkpoints"
$imgDir = Join-Path $ProjectRoot "demo\coco128_clean"
$nImg = 0
if (Test-Path $imgDir) { $nImg = @(Get-ChildItem $imgDir -Recurse -Include *.jpg, *.jpeg, *.png -File).Count }
Add-Row "demo images" $true $(if ($nImg -gt 0) { "PASS" } else { "FAIL" }) "$nImg anh"
Add-Row "manifest" $true $(if (Test-Path (Join-Path $imgDir "manifest.json")) { "PASS" } else { "FAIL" }) "demo\coco128_clean\manifest.json"

# 4. Write-guard that su (host la, task la, read-only)
$guard = @'
import sys, os
from release_control.audit import guard_write, WriteDenied
s = {"task_id": 7}
def denied(h, t):
    try: guard_write(h, t, s)
    except WriteDenied: return True
    return False
ok = denied("https://edufun.ai", 7) and denied("http://localhost:8080", 99)
os.environ["RC_READ_ONLY"] = "1"
ok = ok and denied("http://localhost:8080", 7)
os.environ.pop("RC_READ_ONLY")
try: guard_write("http://localhost:8080", 7, s)
except WriteDenied: ok = False
sys.exit(0 if ok else 1)
'@
$guard | python -X utf8 - 2>$null
Add-Row "write-guard" $true $(if ($LASTEXITCODE -eq 0) { "PASS" } else { "FAIL" }) "chan edufun.ai / task la / READ_ONLY"

# 5. Quyen ghi artifacts\release_control_demo
$art = Join-Path $ProjectRoot "artifacts\release_control_demo"
$w = $false
try { New-Item -ItemType Directory -Force $art | Out-Null; $p = Join-Path $art ".preflight_probe"; Set-Content $p "x"; Remove-Item $p; $w = $true } catch {}
Add-Row "artifacts writable" $true $(if ($w) { "PASS" } else { "FAIL" }) $art

# 6. Endpoint /api/showcase/* (mem)
$base = "http://localhost:$Port"
$live = $false
try { Invoke-WebRequest -Uri "$base/api/showcase/state" -UseBasicParsing -TimeoutSec 3 | Out-Null; $live = $true } catch { if ($_.Exception.Response) { $live = $true } }
if (-not $live) { Add-Row "api:/api/showcase/*" $false "SKIP" "server chua bat (port $Port)" }
else {
    foreach ($ep in @("/api/showcase/state", "/api/showcase/review/cards", "/api/showcase/evidence", "/showcase")) {
        $c = 0
        try { $c = [int](Invoke-WebRequest -Uri "$base$ep" -UseBasicParsing -TimeoutSec 8).StatusCode } catch { if ($_.Exception.Response) { $c = [int]$_.Exception.Response.StatusCode } }
        Add-Row "api:$ep" $false $(if ($c -eq 200) { "PASS" } else { "FAIL" }) "HTTP $c"
    }
}

$rows | Format-Table -AutoSize | Out-String | Write-Host
$critFail = @($rows | Where-Object { $_.Level -eq "CRITICAL" -and $_.Status -ne "PASS" }).Count
$softFail = @($rows | Where-Object { $_.Level -eq "soft" -and $_.Status -eq "FAIL" }).Count
if ($critFail -eq 0) {
    Write-Host "READY" -ForegroundColor Green
    if ($softFail -gt 0) { Write-Host "(canh bao: $softFail muc mem FAIL)" -ForegroundColor Yellow }
    exit 0
}
Write-Host "NOT READY: $critFail muc CRITICAL chua dat" -ForegroundColor Red
exit 1
