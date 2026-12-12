# Policy-prior night run: wait for the policy-labelled corpus, train the two-head net, then
# iterate with policy-guided search (candidate prefix nn2rp) until the deadline.
#
#   powershell -ExecutionPolicy Bypass -File tools\pol_night.ps1 -Until "2026-12-04 09:00"
param(
    [string]$Until = "2026-12-04 09:00",
    [int]$Games = 1200,
    [int]$Workers = 12,
    [double]$SecondsPerGame = 0.5,
    [int]$WaitDeadlineHour = 7
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$Dir = Join-Path $Root "data\learn\pol"
$LogFile = Join-Path $Root "data\learn\pol_night.log"
$Deadline = [datetime]::Parse($Until)

function Say([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $LogFile -Value $line -Encoding utf8
    Write-Output $line
}

Say ("pol night up; deadline {0:yyyy-MM-dd HH:mm}" -f $Deadline)

# ---- 1. wait for the policy corpus generation to stop ----
$stopWaiting = (Get-Date).Date.AddHours($WaitDeadlineHour)
while ((Get-Date) -lt $stopWaiting) {
    $gen = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'seer\.learn\.selfplay' }
    if (-not $gen) { break }
    Start-Sleep -Seconds 120
}
Say "generation stopped"

# ---- 2. train the two-head net on the whole corpus ----
$files = @(Get-ChildItem -Path $Dir -Filter "r*.npz" -ErrorAction SilentlyContinue | Sort-Object Name)
if ($files.Count -eq 0) { Say "no corpus, aborting"; return }
Say ("corpus: {0} batches" -f $files.Count)

$model = Join-Path $Root "data\models\policy_v1.npz"
$cmd = "python -u -m seer.learn.model2 --data " + ($files.FullName -join " ") +
       " --out $model --epochs 30 >> " + (Join-Path $Dir "pol_train.log") + " 2>&1"
Say "train two-head net"
cmd.exe /c $cmd
Say ("train exit " + $LASTEXITCODE)

# ---- 3. iterate with policy-guided search until the deadline ----
if (Test-Path $model) {
    $champion = (Resolve-Path "data\models\value.npz").Path
    Say "start policy-guided rounds"
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "tools\supervise_training.ps1") `
        -Until $Until -Dir "data\learn\pol" -Tag "_pol" -Games $Games -Keep 4 -GenBase "one" `
        -Head "both" -CandidatePrefix "nn2rp" -Features "v3" -Champion ("nn2r:" + $champion) `
        -Workers $Workers -SecondsPerGame $SecondsPerGame
}
else {
    Say "training failed, no rounds"
}
Say "pol night done"
