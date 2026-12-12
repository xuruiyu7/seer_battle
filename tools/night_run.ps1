# Unattended night run: dual-label dataset -> label A/B -> iteration rounds until the deadline.
#
#   powershell -ExecutionPolicy Bypass -File tools\night_run.ps1 -Until "2026-12-02 09:00"
#
# Phase 2: generate data/learn/lab/r0.npz (full-search base = current champion, records search values).
# Phase 3: tools\label_ab.py -> picks the best training target (outcome / search / blend).
# Phase 4: tools\supervise_training.ps1 keeps running rounds until the deadline; this driver
#          restarts it if it dies.  Drop data\learn\STOP to stop early.
param(
    [string]$Until = "2026-12-02 09:00",
    [int]$Games = 1200,
    [int]$Workers = 12,
    [double]$SecondsPerGame = 6.9,
    [int]$MaxRestarts = 8
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$NightLog = Join-Path $Root "data\learn\night.log"
$StopFile = Join-Path $Root "data\learn\STOP"
$Deadline = [datetime]::Parse($Until)

function Say([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $NightLog -Value $line -Encoding utf8
    Write-Output $line
}

$Champion = (Resolve-Path "data\models\value.npz").Path
$LabDir = Join-Path $Root "data\learn\lab"
if (-not (Test-Path $LabDir)) { New-Item -ItemType Directory -Path $LabDir | Out-Null }
$LabData = Join-Path $LabDir "r0.npz"

Say ("night run start; deadline {0:yyyy-MM-dd HH:mm}; champion {1}" -f $Deadline, $Champion)

# ---------------- phase 2 ----------------
if (-not (Test-Path $LabData)) {
    $cmd = "python -u -m seer.learn.selfplay --games $Games --features v2 --workers $Workers " +
           "--explore 0.15 --setup 0.10 --base nn2r:$Champion --out $LabData >> " +
           (Join-Path $LabDir "gen.log") + " 2>&1"
    Say ("phase2: " + $cmd)
    cmd.exe /c $cmd
    Say ("phase2: exit code " + $LASTEXITCODE)
}
else {
    Say "phase2: dataset already present"
}

# ---------------- phase 3 ----------------
$Target = "outcome"
if (Test-Path $LabData) {
    $abLog = Join-Path $LabDir "ab.log"
    $cmd = "python -u tools\label_ab.py --data $LabData --tag _lab --epochs 30 --raw-model $Champion > $abLog 2>&1"
    Say ("phase3: " + $cmd)
    cmd.exe /c $cmd
    $hit = Get-Content $abLog -Encoding utf8 -ErrorAction SilentlyContinue |
        Select-String -Pattern 'TARGET_BEST=(\w+)' | Select-Object -Last 1
    if ($hit) {
        $Target = $hit.Matches[0].Groups[1].Value
        Say ("phase3: best target = " + $Target)
    }
    else {
        Say "phase3: no TARGET_BEST line, falling back to outcome"
    }
}
else {
    Say "phase3: skipped (no dataset)"
}

# ---------------- phase 4 ----------------
$restarts = 0
while ((Get-Date) -lt $Deadline) {
    if (Test-Path $StopFile) { Say "STOP file found"; break }
    if ($restarts -ge $MaxRestarts) { Say "too many supervisor restarts, giving up"; break }

    if ($Target -eq "outcome") {
        $supArgs = @("-Until", $Until, "-Dir", "data\learn\v2", "-Tag", "_v2", "-Games", "1000", "-Keep", "4",
            "-GenBase", "full", "-Target", "outcome", "-SecondsPerGame", "$SecondsPerGame")
    }
    else {
        $supArgs = @("-Until", $Until, "-Dir", "data\learn\lab", "-Tag", "_lab", "-Games", "900", "-Keep", "3",
            "-GenBase", "full", "-Target", $Target, "-Champion", ("nn2r:" + $Champion),
            "-SecondsPerGame", "$SecondsPerGame")
    }
    Say ("phase4: supervise target=" + $Target)
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "tools\supervise_training.ps1") @supArgs
    $restarts = $restarts + 1
    if ((Get-Date) -lt $Deadline) {
        Say ("supervisor exited early; restart " + $restarts)
        Start-Sleep -Seconds 60
    }
}

Say "night run done"
