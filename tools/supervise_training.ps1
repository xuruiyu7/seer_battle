# Keep the self-play value-network iteration running continuously.
#
#   powershell -ExecutionPolicy Bypass -File tools\supervise_training.ps1 -Until "2026-12-01 09:00"
#
# What it does, once a minute:
#   * if a python seer.learn job (iterate or gate) is alive -> do nothing;
#   * if none is alive -> start the next round, with the number of self-play games sized
#     to the time that is actually left (so the last round is not cut off mid-generation);
#   * at the deadline -> stop the running round and exit.
#
# Each launch runs ONE round (`--rounds 1`).  seer.learn.iterate resumes from
# <Dir>\iterations.json, so restarting is cheap: the only thing a crash can lose is the
# round that was in flight.  Drop a file <Dir>\STOP to stop early.
param(
    [string]$Until = "",
    [string]$Dir = "data\learn\v2",
    [string]$Features = "v2",
    [string]$Tag = "_v2",
    [string]$Champion = "data\models\value_r1.npz",
    [string]$GenBase = "one",
    [string]$Target = "outcome",
    [string]$Init = "none",
    [string]$Head = "value",
    [string]$CandidatePrefix = "nn2r",
    [int]$FtEpochs = 6,
    [double]$FtLr = 0.0005,
    [double]$Explore = 0.15,
    [double]$Setup = 0.10,
    [int]$Workers = 12,
    [int]$Games = 6000,
    [int]$Pairs = 100,
    [int]$Keep = 4,
    [double]$SecondsPerGame = 0.6,
    [int]$MinGames = 200
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$DirFull = (Resolve-Path -Path $Dir).Path
$LogFile = Join-Path $DirFull "supervisor.log"
$StopFile = Join-Path $DirFull "STOP"
$PidFile = Join-Path $DirFull "runner.pid"

if (-not $Until) { $Until = (Get-Date -Hour 9 -Minute 0 -Second 0).ToString("yyyy-MM-dd HH:mm:ss") }
$Deadline = [datetime]::Parse($Until)

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

function Say([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $LogFile -Value $line -Encoding utf8
    Write-Output $line
}

function Find-Round {
    try {
        return Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction Stop |
            Where-Object { $_.CommandLine -match 'seer\.learn' } | Select-Object -First 1
    }
    catch { return $null }
}

function Start-Round([int]$nGames) {
    $used = @(Get-ChildItem -Path $DirFull -Filter "iterate_run*.log" -ErrorAction SilentlyContinue |
            ForEach-Object { if ($_.BaseName -match 'iterate_run(\d+)$') { [int]$Matches[1] } })
    $run = 1
    if ($used.Count -gt 0) { $run = ($used | Measure-Object -Maximum).Maximum + 1 }
    $outLog = Join-Path $DirFull ("iterate_run{0}.log" -f $run)

    $modelArg = if ($Champion -like "*:*") { $Champion } else { "nn2:" + (Resolve-Path $Champion).Path }
    $argv = @("-u", "-m", "seer.learn.iterate",
        "--dir", $DirFull,
        "--features", $Features, "--tag", $Tag, "--champion", $modelArg,
        "--gen-base", $GenBase,
        "--target", $Target, "--init", $Init, "--head", $Head,
        "--candidate-prefix", $CandidatePrefix, "--ft-epochs", "$FtEpochs", "--ft-lr", "$FtLr",
        "--explore", "$Explore", "--setup", "$Setup",
        "--rounds", "1", "--games", "$nGames", "--pairs", "$Pairs",
        "--workers", "$Workers", "--keep", "$Keep")
    $line = "python " + ($argv -join " ") + " >> " + $outLog + " 2>&1"
    Say ("start ({0} games): {1}" -f $nGames, $outLog)
    Start-Process -FilePath "cmd.exe" -ArgumentList @("/c", $line) -WorkingDirectory $Root -WindowStyle Hidden | Out-Null
    # Record the python PID (not cmd's) so tools\train_iterate.ps1 -Status/-Stop agree.
    for ($i = 0; $i -lt 15; $i++) {
        Start-Sleep -Seconds 2
        $p = Find-Round
        if ($p) { $p.ProcessId | Set-Content -Path $PidFile -Encoding ascii; break }
    }
}

Say ("supervisor up; deadline {0:yyyy-MM-dd HH:mm}; dir {1}" -f $Deadline, $DirFull)
$lastStart = Get-Date "2000-01-01"

while ($true) {
    if (Test-Path $StopFile) {
        Say "STOP file found, stopping."
        break
    }
    $now = Get-Date
    if ($now -ge $Deadline) {
        Say ("deadline {0:HH:mm} reached." -f $Deadline)
        break
    }
    $proc = Find-Round
    if ($proc) { Start-Sleep -Seconds 60; continue }

    # Do not start a round that cannot finish: generation only saves at the very end,
    # so a round cut off by the deadline throws away everything it generated.
    # Size this round to the time actually left (40 min reserved for train + gate eval).
    $span = $Deadline - (Get-Date)
    $left = $span.TotalMinutes
    $affordable = [math]::Floor(($left - 40) * 60 / $SecondsPerGame)
    if ($affordable -gt $Games) { $affordable = $Games }
    if ($affordable -lt $MinGames) {
        Say ("only {0:N0} min left (affords {1} games); not starting another round." -f $left, [math]::Max(0, $affordable))
        break
    }
    if ($affordable -lt $Games) { Say ("time left {0:N0} min -> this round will generate {1} games instead of {2}." -f $left, $affordable, $Games) }

    # Nothing running: restart, but back off if the last attempt died immediately.
    if (((Get-Date) - $lastStart).TotalSeconds -lt 120) {
        Say "last round exited within 2 minutes; waiting 120s before retry."
        Start-Sleep -Seconds 120
    }
    Start-Round $affordable
    $lastStart = Get-Date
    Start-Sleep -Seconds 45
}

# Deadline or STOP: stop whatever is still running, then report.
$proc = Find-Round
if ($proc) {
    Say ("stopping PID {0} (and its pool workers)." -f $proc.ProcessId)
    taskkill /PID $proc.ProcessId /T /F | Out-Null
}
Say "supervisor done."



