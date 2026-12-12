# Launch / inspect / stop the self-play value-network iteration (seer.learn.iterate).
#
#   powershell -ExecutionPolicy Bypass -File tools\train_iterate.ps1 -Status
#   powershell -ExecutionPolicy Bypass -File tools\train_iterate.ps1 -Stop
#   powershell -ExecutionPolicy Bypass -File tools\train_iterate.ps1        # start
#
# Defaults: v2 features, data\learn\v2, initial champion data\models\value_r1.npz.
# The Python process is started detached (Start-Process) so it keeps running when the
# calling shell / chat session goes away.  Every finished round is appended to
# <Dir>\iterations.json, so a restart resumes at the next round (the only loss is the
# round that was in flight).
param(
    [switch]$Status,
    [switch]$Stop,
    [string]$Dir = "data\learn\v2",
    [int]$Rounds = 10,
    [string]$Features = "v2",
    [string]$Tag = "_v2",
    [string]$Champion = "data\models\value_r1.npz",
    [int]$Workers = 12,
    [int]$Games = 6000,
    [int]$Pairs = 100,
    [int]$Keep = 4
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Test-Path $Dir)) { New-Item -ItemType Directory -Path $Dir | Out-Null }
$DirFull = (Resolve-Path -Path $Dir).Path
$PidFile = Join-Path $DirFull "runner.pid"

function Get-Runner {
    if (Test-Path $PidFile) {
        $id = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($id) {
            $proc = Get-Process -Id ([int]$id) -ErrorAction SilentlyContinue
            if ($null -ne $proc) { return $proc }
        }
    }
    # Fallback: find it by command line, so -Status/-Stop also work for a run that was
    # started some other way (e.g. directly from a terminal).
    try {
        $found = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction Stop |
            Where-Object { $_.CommandLine -match 'seer\.learn' } | Select-Object -First 1
    }
    catch { $found = $null }
    if ($found) {
        $found.ProcessId | Set-Content -Path $PidFile -Encoding ascii
        return Get-Process -Id $found.ProcessId -ErrorAction SilentlyContinue
    }
    return $null
}

function Show-Progress {
    $iter = Join-Path $DirFull "iterations.json"
    if (Test-Path $iter) {
        $history = Get-Content $iter -Raw -Encoding utf8 | ConvertFrom-Json
        if ($history -isnot [array]) { $history = @($history) }
        Write-Output ("finished rounds: {0}" -f $history.Count)
        foreach ($h in $history) {
            $verdict = if ($h.promoted) { "PROMOTED" } else { "not promoted" }
            Write-Output ("  round {0}  {1}  score {2:P1} [{3:P0}, {4:P0}] over {5} games  {6}  val logloss {7:N4}" -f `
                    $h.round, (Split-Path $h.candidate -Leaf), $h.score, $h.ci[0], $h.ci[1], $h.games, $verdict, $h.val_logloss)
        }
    }
    else {
        Write-Output "finished rounds: 0 (no iterations.json yet)"
    }
    $log = Get-ChildItem -Path $DirFull -Filter "iterate_run*.log" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime | Select-Object -Last 1
    if ($log) {
        Write-Output ("`n--- {0} (last 12 lines, written {1:HH:mm:ss}) ---" -f $log.Name, $log.LastWriteTime)
        Get-Content $log.FullName -Encoding utf8 -Tail 12
    }
}

if ($Status) {
    $proc = Get-Runner
    if ($proc) {
        Write-Output ("running: PID {0}, started {1}, CPU {2:N0}s, memory {3:N0} MB" -f `
                $proc.Id, $proc.StartTime, $proc.CPU, ($proc.WorkingSet64 / 1MB))
    }
    else {
        Write-Output "not running."
    }
    Show-Progress
    return
}

if ($Stop) {
    $proc = Get-Runner
    if (-not $proc) { Write-Output "not running."; return }
    # /T kills the pool workers too; a bare Stop-Process leaves orphans on Windows.
    taskkill /PID $proc.Id /T /F | Out-Null
    Start-Sleep -Milliseconds 800
    if (Get-Runner) { Write-Output "still alive, stop failed." } else { Write-Output ("stopped PID {0}." -f $proc.Id) }
    return
}

# ---- start ----------------------------------------------------------------
$existing = Get-Runner
if ($existing) {
    Write-Output ("already running: PID {0} (use -Stop first, or -Status to watch)" -f $existing.Id)
    Show-Progress
    return
}

$modelArg = if ($Champion -like "*:*") { $Champion } else { "nn2:" + (Resolve-Path $Champion).Path }
$used = @(Get-ChildItem -Path $DirFull -Filter "iterate_run*.log" -ErrorAction SilentlyContinue |
        ForEach-Object { if ($_.BaseName -match 'iterate_run(\d+)$') { [int]$Matches[1] } })
$run = 1
if ($used.Count -gt 0) { $run = ($used | Measure-Object -Maximum).Maximum + 1 }
$outLog = Join-Path $DirFull ("iterate_run{0}.log" -f $run)
$errLog = Join-Path $DirFull ("iterate_run{0}.err" -f $run)

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$argv = @("-m", "seer.learn.iterate",
    "--dir", $DirFull,
    "--features", $Features, "--tag", $Tag, "--champion", $modelArg,
    "--rounds", "$Rounds", "--games", "$Games", "--pairs", "$Pairs",
    "--workers", "$Workers", "--keep", "$Keep")

Write-Output ("starting: python {0}" -f ($argv -join " "))
Write-Output ("log: {0}" -f $outLog)
$proc = Start-Process -FilePath "python" -ArgumentList $argv -WorkingDirectory $Root `
    -RedirectStandardOutput $outLog -RedirectStandardError $errLog `
    -WindowStyle Hidden -PassThru
$proc.Id | Set-Content -Path $PidFile -Encoding ascii
Start-Sleep -Seconds 4
$alive = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
if ($alive) {
    Write-Output ("started PID {0}; runs in the background (survives closing this window / chat)." -f $proc.Id)
}
else {
    Write-Output "exited immediately; tail of .err:"
    Get-Content $errLog -Tail 25 -ErrorAction SilentlyContinue
}
