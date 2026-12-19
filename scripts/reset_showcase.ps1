# Reset trang thai trinh chieu. Mac dinh KHONG xoa task CVAT. -CleanupTasks: chi xoa task co id ghi trong session.json cua showcase.
param([switch]$CleanupTasks)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot
$demo = Join-Path $ProjectRoot "artifacts\release_control_demo"
$showFile = Join-Path $demo "showcase_session.json"
$liveFile = Join-Path $demo "session.json"

# Chi cham file nam trong artifacts\release_control_demo
if (-not ((Resolve-Path $demo -ErrorAction SilentlyContinue))) { Write-Host "Chua co $demo, khong co gi de reset."; exit 0 }

$taskId = $null
if (Test-Path $showFile) {
    $s = Get-Content $showFile -Raw -Encoding utf8 | ConvertFrom-Json
    $taskId = $s.local_cvat_task_id
    $s | Add-Member -NotePropertyName snapshot_digest -NotePropertyValue $null -Force
    $s | Add-Member -NotePropertyName last_completed_stage -NotePropertyValue $null -Force
    $s | Add-Member -NotePropertyName event_log -NotePropertyValue @() -Force
    $s | Add-Member -NotePropertyName artifacts -NotePropertyValue ([pscustomobject]@{}) -Force
    [IO.File]::WriteAllText($showFile, ($s | ConvertTo-Json -Depth 20), (New-Object Text.UTF8Encoding($false)))
    Write-Host "Da reset phan presentation cua showcase_session.json (task CVAT giu nguyen)."
} else {
    Write-Host "Chua co showcase_session.json."
}
$prov = Join-Path $demo "provenance.json"
if (Test-Path $prov) { Remove-Item $prov -Force; Write-Host "Da xoa provenance.json" }

if ($CleanupTasks) {
    if (-not (Test-Path $liveFile)) { Write-Host "Khong co session.json, khong xoa gi."; exit 0 }
    $live = Get-Content $liveFile -Raw -Encoding utf8 | ConvertFrom-Json
    if ($null -eq $taskId -or "$($live.task_id)" -ne "$taskId") {
        Write-Host "TU CHOI cleanup: task trong session.json ($($live.task_id)) khong khop task cua showcase ($taskId)." -ForegroundColor Red
        exit 3
    }
    python -X utf8 -m release_control.cli_live cleanup
    exit $LASTEXITCODE
}
Write-Host "Khong xoa task CVAT (dung -CleanupTasks neu muon)."
