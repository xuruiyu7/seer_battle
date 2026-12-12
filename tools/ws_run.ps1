# Warm-start iteration run: fine-tune from the current champion instead of training from scratch.
#
#   powershell -ExecutionPolicy Bypass -File tools\ws_run.ps1 -Until "2026-12-02 22:00"
#
# Seeds data\learn\ws with the dual-label corpus (copied from data\learn\lab), then runs
# iterate rounds with --init auto until the deadline.  Each round: fine-tune from the champion
# on the last few datasets -> gate vs the champion -> generate new full-search data.
param(
    [string]$Until = "2026-12-02 22:00",
    [int]$Games = 900,
    [int]$Workers = 12,
    [double]$SecondsPerGame = 6.9,
    [int]$MaxRestarts = 6
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$LogFile = Join-Path $Root "data\learn\ws.log"
$StopFile = Join-Path $Root "data\learn\STOP"
$Deadline = [datetime]::Parse($Until)

function Say([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $LogFile -Value $line -Encoding utf8
    Write-Output $line
}

$Ws = Join-Path $Root "data\learn\ws"
if (-not (Test-Path $Ws)) { New-Item -ItemType Directory -Path $Ws | Out-Null }
foreach ($f in Get-ChildItem -Path (Join-Path $Root "data\learn\lab") -Filter "r*.npz" -ErrorAction SilentlyContinue) {
    $target = Join-Path $Ws $f.Name
    if (-not (Test-Path $target)) { Copy-Item $f.FullName $target; Say ("seeded " + $f.Name) }
}

$Champion = (Resolve-Path "data\models\value.npz").Path
Say ("ws run start; deadline {0:yyyy-MM-dd HH:mm}; champion {1}" -f $Deadline, $Champion)

$restarts = 0
while ((Get-Date) -lt $Deadline) {
    if (Test-Path $StopFile) { Say "STOP file found"; break }
    if ($restarts -ge $MaxRestarts) { Say "too many restarts, giving up"; break }
    $left = ($Deadline - (Get-Date)).TotalMinutes
    if ($left -lt 60) { Say ("only {0:N0} min left, stopping" -f $left); break }

    $supArgs = @("-Until", $Until, "-Dir", "data\learn\ws", "-Tag", "_ws", "-Games", "$Games", "-Keep", "3",
        "-GenBase", "full", "-Target", "outcome", "-Init", "auto",
        "-Champion", ("nn2r:" + $Champion), "-SecondsPerGame", "$SecondsPerGame")
    Say "supervise warm-start rounds"
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "tools\supervise_training.ps1") @supArgs
    $restarts = $restarts + 1
    if ((Get-Date) -lt $Deadline) { Say ("supervisor exited; restart " + $restarts); Start-Sleep -Seconds 60 }
}
Say "ws run done"
