# Continuous v5 (122d tactical features + 177d clean policy prior) self-play iteration loop.
# Pure ASCII for Windows PowerShell 5.1 compatibility.
#
#   powershell -ExecutionPolicy Bypass -File tools\overnight_v5.ps1 -Until "2026-12-10 22:00"
#
# Drop data\learn\v5\STOP to stop gracefully after the current step.
param(
    [string]$Until = "2026-12-10 22:00",
    [string]$Dir = "data\learn\v5",
    [string]$ModelTag = "v5",
    [string]$GenPrefix = "nn2pt",
    [string]$CandPrefix = "nn2pt",
    [int]$Games = 2400,
    [int]$GatePairs = 200,
    [int]$Keep = 8,
    [int]$DropR0AfterFull = 5,
    [int]$Workers = 12,
    [int]$Epochs = 25,
    [double]$L2 = 0.0003,
    [double]$Dropout = 0.15,
    [double]$Explore = 0.10,
    [double]$Setup = 0.08
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

$DirFull = Join-Path $Root $Dir
if (-not (Test-Path $DirFull)) { New-Item -ItemType Directory -Path $DirFull | Out-Null }
$LogFile = Join-Path $DirFull "overnight.log"
$StopFile = Join-Path $DirFull "STOP"
$Deadline = [datetime]::Parse($Until)

function Say([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $LogFile -Value $line -Encoding utf8
    Write-Output $line
}

function Next-BatchIndex {
    $files = @(Get-ChildItem -Path $DirFull -Filter "r*.npz" -ErrorAction SilentlyContinue)
    $maxIdx = -1
    foreach ($f in $files) {
        if ($f.BaseName -match '^r(\d+)$') {
            $n = [int]$Matches[1]
            if ($n -gt $maxIdx) { $maxIdx = $n }
        }
    }
    return $maxIdx + 1
}

function Next-RoundIndex {
    $iterFile = Join-Path $DirFull "iterations.json"
    if (Test-Path $iterFile) {
        try {
            $arr = ConvertFrom-Json (Get-Content $iterFile -Raw -Encoding utf8)
            return @($arr).Count + 1
        } catch {}
    }
    return 1
}

function Wait-IfBusy {
    while ((Get-Date) -lt $Deadline) {
        if (Test-Path $StopFile) { return }
        $busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -match 'seer\.(learn\.(selfplay|model|model2|gate|iterate)|team\.optimize)' }
        if (-not $busy) { return }
        Start-Sleep -Seconds 30
    }
}

Say ("overnight_v5 up; deadline {0:yyyy-MM-dd HH:mm}; gen={1} ({2} games); cand={3}; gate={4} pairs; l2={5}; drop={6}" -f $Deadline, $GenPrefix, $Games, $CandPrefix, $GatePairs, $L2, $Dropout)

Wait-IfBusy

while ((Get-Date) -lt $Deadline) {
    if (Test-Path $StopFile) { Say "STOP file detected, exiting."; break }

    $leftMin = ($Deadline - (Get-Date)).TotalMinutes
    if ($leftMin -lt 45) {
        Say ("only {0:N0} min left, stopping cleanly." -f $leftMin)
        break
    }

    $champion = (Resolve-Path "data\models\value.npz").Path
    $batchIdx = Next-BatchIndex
    $outData = Join-Path $DirFull ("r{0}.npz" -f $batchIdx)
    $seed = 500 + $batchIdx

    # 1. Generate clean v4p self-play batch with current champion
    Say ("batch r{0}: generating {1} games with {2}:value.npz (seed={3})" -f $batchIdx, $Games, $GenPrefix, $seed)
    $genLog = Join-Path $DirFull ("gen_r{0}.log" -f $batchIdx)
    $cmd = "python -u -m seer.learn.selfplay --games $Games --seed $seed --features v4p " +
           "--base ${GenPrefix}:$champion --explore $Explore --setup $Setup --workers $Workers " +
           "--out $outData > $genLog 2>&1"
    cmd.exe /c $cmd
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $outData)) {
        Say ("batch r{0} generation FAILED (exit={1}), waiting 60s before retry" -f $batchIdx, $LASTEXITCODE)
        Start-Sleep -Seconds 60
        continue
    }
    Say ("batch r{0} generated successfully." -f $batchIdx)

    if (Test-Path $StopFile) { Say "STOP file detected after generation, exiting."; break }

    # 2. Collect training batches: drop nn1 seed batch r0 once we have >= DropR0AfterFull full-search batches
    $allFiles = @(Get-ChildItem -Path $DirFull -Filter "r*.npz" | Sort-Object { [int]($_.BaseName.Substring(1)) })
    $fullFiles = @($allFiles | Where-Object { $_.BaseName -ne "r0" })
    if ($fullFiles.Count -ge $DropR0AfterFull) {
        $poolFiles = $fullFiles
    } else {
        $poolFiles = $allFiles
    }
    if ($poolFiles.Count -gt $Keep) {
        $used = $poolFiles[($poolFiles.Count - $Keep)..($poolFiles.Count - 1)]
    } else {
        $used = $poolFiles
    }
    $dataArg = ($used.FullName -join " ")
    $roundIdx = Next-RoundIndex
    $candModel = Join-Path $Root ("data\models\value_{0}_r{1}.npz" -f $ModelTag, $roundIdx)

    $hiddenArg = if ($used.Count -ge 3) { "128 64" } else { "64 32" }
    $lrArg = if ($used.Count -ge 3) { "0.0015" } else { "0.002" }

    Say ("round {0}: training 122d v4 ValueNet ({1}, l2={2}, drop={3}, cos) on {4} batches ({5}..{6}) -> {7}" -f $roundIdx, $hiddenArg, $L2, $Dropout, $used.Count, $used[0].BaseName, $used[$used.Count - 1].BaseName, (Split-Path -Leaf $candModel))
    $trainLog = Join-Path $DirFull ("train_r{0}.log" -f $roundIdx)
    $cmd = "python -u -m seer.learn.model --data $dataArg --dim 122 --hidden $hiddenArg --lr $lrArg " +
           "--l2 $L2 --dropout $Dropout --cosine --epochs $Epochs --out $candModel > $trainLog 2>&1"
    cmd.exe /c $cmd
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $candModel)) {
        Say ("round {0} value training FAILED (exit={1})" -f $roundIdx, $LASTEXITCODE)
        continue
    }

    # 3. Refresh policy_v2.npz on latest batches
    $polTmp = Join-Path $Root "data\models\policy_v2_tmp.npz"
    $polOut = Join-Path $Root "data\models\policy_v2.npz"
    $polLog = Join-Path $DirFull ("policy_r{0}.log" -f $roundIdx)
    Say ("round {0}: refreshing policy_v2.npz on {1} batches" -f $roundIdx, $used.Count)
    $cmd = "python -u -m seer.learn.model2 --data $dataArg --hidden 128 64 --lr 0.001 --l2 0.0002 --policy-weight 0.5 " +
           "--epochs 20 --out $polTmp > $polLog 2>&1"
    cmd.exe /c $cmd
    if ($LASTEXITCODE -eq 0 -and (Test-Path $polTmp)) {
        Move-Item -Path $polTmp -Destination $polOut -Force
        Say ("round {0}: policy_v2.npz updated." -f $roundIdx)
    }

    # 4. Gate candidate vs current champion
    $gateLog = Join-Path $DirFull ("gate_r{0}.log" -f $roundIdx)
    Say ("round {0}: gating {1}:{2} vs {1}:value.npz ({3} pairs)" -f $roundIdx, $CandPrefix, (Split-Path -Leaf $candModel), $GatePairs)
    $cmd = "python -u -m seer.learn.gate --dir $DirFull --candidate $candModel " +
           "--champion ${CandPrefix}:$champion --prefix $CandPrefix --pairs $GatePairs --workers $Workers --write > $gateLog 2>&1"
    cmd.exe /c $cmd
    $hit = Get-Content $gateLog -Encoding utf8 -ErrorAction SilentlyContinue | Select-String 'PROMOTED=' | Select-Object -Last 1
    if ($hit) { Say ("round {0} gate: {1}" -f $roundIdx, $hit.Line) }
    else { Say ("round {0} gate exited {1}" -f $roundIdx, $LASTEXITCODE) }
}

Say "overnight_v5 done."
