# Evening run: wait for the big corpus, retrain a value net on all of it, then gate it.
#
#   powershell -ExecutionPolicy Bypass -File tools\final_run.ps1 -Until "2026-12-04 21:00"
param(
    [string]$Until = "2026-12-04 21:00",
    [string]$StopGenAt = "19:40",
    [int]$GatePairs = 150,
    [int]$Epochs = 30
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$LogFile = Join-Path $Root "data\learn\final.log"
function Say([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $LogFile -Value $line -Encoding utf8
    Write-Output $line
}

$stop = [datetime]::Parse((Get-Date).ToString("yyyy-MM-dd") + " " + $StopGenAt)
$deadline = [datetime]::Parse($Until)
Say ("final run up; stop generation at {0:HH:mm}, gate by {1:HH:mm}" -f $stop, $deadline)

# ---- wait for generation to stop ----
while ((Get-Date) -lt $stop) {
    $gen = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'seer\.learn\.selfplay' }
    if (-not $gen) { break }
    Start-Sleep -Seconds 120
}
Say "generation stopped"

# ---- retrain on v3 + v4 ----
$files = @()
foreach ($dir in @("data\learn\v3", "data\learn\v4")) {
    $files += @(Get-ChildItem -Path (Join-Path $Root $dir) -Filter "r*.npz" -ErrorAction SilentlyContinue | Sort-Object Name)
}
if ($files.Count -eq 0) { Say "no corpus, aborting"; return }
Say ("corpus: {0} batches, {1:N0} MB" -f $files.Count, (($files | Measure-Object Length -Sum).Sum / 1MB))

$model = Join-Path $Root "data\models\value_v4_r0.npz"
$cmd = "python -u -m seer.learn.model --data " + ($files.FullName -join " ") +
       " --out $model --epochs $Epochs >> " + (Join-Path $Root "data\learn\final_train.log") + " 2>&1"
Say "train value net on the big corpus"
cmd.exe /c $cmd
Say ("train exit " + $LASTEXITCODE)

# ---- gate ----
if (Test-Path $model) {
    $champion = (Resolve-Path "data\models\value.npz").Path
    $gateLog = Join-Path $Root "data\learn\final_gate.log"
    $cmd = "python -u -m seer.learn.gate --dir data\learn\v4 --candidate $model --champion nn2r:$champion " +
           "--pairs $GatePairs --write > $gateLog 2>&1"
    Say "gate vs champion"
    cmd.exe /c $cmd
    $line = (Get-Content $gateLog -Encoding utf8 -ErrorAction SilentlyContinue | Select-String 'PROMOTED=' | Select-Object -Last 1)
    Say ("gate: " + $line.Line)
}
Say "final run done"
