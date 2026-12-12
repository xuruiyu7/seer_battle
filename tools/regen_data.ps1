# Regenerate self-play data under the corrected type chart (the old corpus used the wrong rule).
#
#   powershell -ExecutionPolicy Bypass -File tools\regen_data.ps1 -Until "2026-12-03 08:00"
#
# Writes batches into data\learn\v3\r0.npz, r1.npz, ...  Base for generation is the current
# champion (data\models\value.npz).  Drop data\learn\STOP to stop early.
param(
    [string]$Until = "2026-12-03 08:00",
    [int]$Games = 1200,
    [int]$Workers = 12,
    [double]$SecondsPerGame = 6.9,
    [string]$Base = "nn2r",
    [string]$Dir = "data\learn\v3",
    [string]$Features = "v2"
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$Dir = Join-Path $Root $Dir
if (-not (Test-Path $Dir)) { New-Item -ItemType Directory -Path $Dir | Out-Null }
$LogFile = Join-Path $Dir "regen.log"
$StopFile = Join-Path $Root "data\learn\STOP"
$Deadline = [datetime]::Parse($Until)

function Say([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $LogFile -Value $line -Encoding utf8
    Write-Output $line
}

$Champion = (Resolve-Path "data\models\value.npz").Path
$index = @(Get-ChildItem -Path $Dir -Filter "r*.npz" -ErrorAction SilentlyContinue).Count
Say ("regen start; deadline {0:yyyy-MM-dd HH:mm}; champion {1}; next index {2}" -f $Deadline, $Champion, $index)

while ((Get-Date) -lt $Deadline) {
    if (Test-Path $StopFile) { Say "STOP file found"; break }
    $left = ($Deadline - (Get-Date)).TotalMinutes
    $n = [math]::Min($Games, [math]::Floor(($left - 20) * 60 / $SecondsPerGame))
    if ($n -lt 100) { Say ("only {0:N0} min left, stopping" -f $left); break }

    $out = Join-Path $Dir ("r{0}.npz" -f $index)
    Say ("batch {0}: {1} games -> {2}" -f $index, $n, $out)
    $cmd = "python -u -m seer.learn.selfplay --games $n --seed $index --features $Features --workers $Workers " +
           "--explore 0.15 --setup 0.10 --base ${Base}:$Champion --out $out >> " + (Join-Path $Dir "gen.log") + " 2>&1"
    $proc = Start-Process -FilePath "cmd.exe" -ArgumentList @("/c", $cmd) -WorkingDirectory $Root -WindowStyle Hidden -PassThru
    $budget = (Get-Date).AddSeconds($n * 4 + 900)
    while ((Get-Date) -lt $budget -and (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue)) {
        Start-Sleep -Seconds 15
    }
    if (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue) {
        Say ("batch {0} exceeded time budget, killing" -f $index)
        taskkill /PID $proc.Id /T /F | Out-Null
        Start-Sleep -Seconds 5
    }
    if (Test-Path $out) {
        Say ("batch {0} done" -f $index)
        $index = $index + 1
    }
    else {
        Say ("batch {0} FAILED, retrying in 60s" -f $index)
        Start-Sleep -Seconds 60
    }
}
Say "regen done"
