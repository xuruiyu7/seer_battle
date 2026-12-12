# Day plan: (A) re-check round 10 with 600 games, (B) warm-start iteration rounds until the deadline.
#
#   powershell -ExecutionPolicy Bypass -File tools\day_run.ps1 -Until "2026-12-02 22:00"
#
# Phase A runs without --write so iterations.json is not polluted by a duplicate round entry;
# if the candidate wins, its model file is copied to data\models\value.npz (the champion).
param(
    [string]$Until = "2026-12-02 22:00",
    [int]$Games = 900,
    [int]$Workers = 12,
    [double]$SecondsPerGame = 6.9
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$LogFile = Join-Path $Root "data\learn\day.log"
function Say([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $LogFile -Value $line -Encoding utf8
    Write-Output $line
}

$Deadline = [datetime]::Parse($Until)
Say ("day run start; deadline {0:yyyy-MM-dd HH:mm}" -f $Deadline)

# ---- A: re-check round 10 with 600 games (once) ----
$v2 = Join-Path $Root "data\learn\v2"
$marker = Join-Path $v2 ".gate10_recheck"
if (-not (Test-Path $marker)) {
    $gateLog = Join-Path $v2 "gate_r10.log"
    $champ = (Resolve-Path "data\models\value.npz").Path
    $cmd = "python -u -m seer.learn.gate --dir $v2 --candidate data\models\value_v2_r10.npz " +
           "--champion nn2r:$champ --pairs 300 > $gateLog 2>&1"
    Say ("gate: " + $cmd)
    cmd.exe /c $cmd
    $hit = Get-Content $gateLog -Encoding utf8 -ErrorAction SilentlyContinue |
        Select-String -Pattern 'PROMOTED=1' | Select-Object -Last 1
    if ($hit) {
        Copy-Item "data\models\value_v2_r10.npz" "data\models\value.npz" -Force
        Say "gate: r10 PROMOTED to champion (value.npz updated)"
    }
    else {
        Say "gate: r10 not promoted"
    }
    New-Item -ItemType File -Path $marker -Force | Out-Null
}
else {
    Say "gate: re-check already done"
}

# ---- B: warm-start rounds through the delegated supervisor ----
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "tools\ws_run.ps1") `
    -Until $Until -Games $Games -Workers $Workers -SecondsPerGame $SecondsPerGame

Say "day run done"
