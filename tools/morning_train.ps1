# Morning job: after the self-play corpus finishes, retrain the value net on the whole corpus
# and run the promotion gate against the current champion.
#
#   powershell -ExecutionPolicy Bypass -File tools\morning_train.ps1 -Deadline "2026-12-03 08:30"
#
# Waits for any running seer.learn.selfplay to finish (the regen driver stops at 08:00), then:
#   1. train data/models/value_v3_r0.npz on every data\learn\v3\r*.npz (train/val/test split);
#   2. gate it against the current champion (data\models\value.npz) and promote if it wins.
param(
    [string]$Deadline = "2026-12-03 08:30",
    [int]$GatePairs = 150,
    [int]$Workers = 12,
    [int]$Epochs = 30
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$LogFile = Join-Path $Root "data\learn\morning.log"
$Dir = Join-Path $Root "data\learn\v3"

function Say([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $LogFile -Value $line -Encoding utf8
    Write-Output $line
}

Say "morning job up; waiting for the corpus to finish"

# ---- 1. wait for self-play generation to stop ----
$limit = [datetime]::Parse($Deadline)
while ((Get-Date) -lt $limit) {
    $gen = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'seer\.learn\.selfplay' }
    if (-not $gen) { break }
    Start-Sleep -Seconds 120
}
Say "generation stopped"

# ---- 2. full retrain ----
$files = @(Get-ChildItem -Path $Dir -Filter "r*.npz" -ErrorAction SilentlyContinue | Sort-Object Name)
if ($files.Count -eq 0) { Say "no corpus files, aborting"; return }
$total = ($files | Measure-Object -Property Length -Sum).Sum
Say ("corpus: {0} batches, {1:N1} MB" -f $files.Count, ($total / 1MB))

$model = Join-Path $Root "data\models\value_v3_r0.npz"
$cmd = "python -u -m seer.learn.model --data " + ($files.FullName -join " ") +
       " --out $model --epochs $Epochs >> " + (Join-Path $Root "data\learn\morning_train.log") + " 2>&1"
Say ("train: " + $cmd)
cmd.exe /c $cmd
Say ("train exit " + $LASTEXITCODE)
if (-not (Test-Path $model)) { Say "training failed, aborting"; return }

# ---- 3. gate against the current champion ----
$champion = (Resolve-Path "data\models\value.npz").Path
$gateLog = Join-Path $Root "data\learn\morning_gate.log"
$cmd = "python -u -m seer.learn.gate --dir $Dir --candidate $model --champion nn2r:$champion " +
       "--pairs $GatePairs --write > $gateLog 2>&1"
Say ("gate: " + $cmd)
cmd.exe /c $cmd
$hit = Get-Content $gateLog -Encoding utf8 -ErrorAction SilentlyContinue |
    Select-String -Pattern 'PROMOTED=1' | Select-Object -Last 1
if ($hit) { Say "RESULT: promoted -> value.npz replaced by the new v3 net" }
else { Say "RESULT: not promoted, champion unchanged" }
Say ("gate: " + ((Get-Content $gateLog -Encoding utf8 | Select-String 'PROMOTED=' | Select-Object -Last 1).Line))
Say "morning job done"
