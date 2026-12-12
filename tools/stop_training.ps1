# 停掉估值网络训练：杀掉 seer.learn 主进程以及它的全部子进程（进程池 worker）。
# 只杀主进程不够——Windows 上进程池的 worker 不会跟着退出（2026-11-30 就是这样两个训练叠在一起导致蓝屏）。
#   powershell -ExecutionPolicy Bypass -File tools\stop_training.ps1

$all = Get-CimInstance Win32_Process
$roots = $all | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match "seer\.learn" }
if (-not $roots) { Write-Output "没有在跑的训练"; exit 0 }

function Get-Descendants([int]$parentId) {
    $children = $all | Where-Object { $_.ParentProcessId -eq $parentId }
    foreach ($child in $children) {
        Get-Descendants $child.ProcessId
        $child.ProcessId
    }
}

$targets = @()
foreach ($root in $roots) {
    $targets += Get-Descendants $root.ProcessId
    $targets += $root.ProcessId
}
foreach ($id in ($targets | Select-Object -Unique)) {
    try { Stop-Process -Id $id -Force -ErrorAction Stop; Write-Output "已停止 $id" } catch {}
}
