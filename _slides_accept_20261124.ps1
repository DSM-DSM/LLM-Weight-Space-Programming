# 演示页前三处重构 · 独立验收脚本（2026-11-24 演示日前夜）
#
# 对应工单 96b1fcd1d0b544fbc9b53ce69ad8fa6d 的 ACCEPTANCE COMMANDS 十条。
# 与 _slides_accept_20261123.ps1 并存（旧脚本不改不删），只验收本轮三处改动：
#   ① 删 2.3 节；② 3.1 改为 50 轮会话真实初始任务书的分点并落盘原文；
#   ③ 3.5 改为 50 轮折线图并吸收删除原 3.2–3.4，第三章编号顺延为 3.1–3.6。
#
# 用法（仓库根或任意目录均可，脚本内全部用绝对路径）：
#   pwsh -NoProfile -File D:\LLM-Weight-Space-Programming\_slides_accept_20261124.ps1
# 结果：十条全部通过 exit 0；任何一条失败逐条打印 FAIL 原因并 exit 1。
# 说明：原命令里的 exit 0 / exit 1 在这里落成「每条一条判定 + 汇总 exit」，
#       判定表达式与工单命令逐字对应（第 8、9 条额外要求生成器退出码为 0）。

$ErrorActionPreference = 'Continue'

$Repo = 'D:\LLM-Weight-Space-Programming'
$Html = 'D:\LLM-Weight-Space-Programming\breakout-minatar\slides\SLIDES_weight_space_breakout.html'
$Png  = 'D:\LLM-Weight-Space-Programming\breakout-minatar\figs\fig_w32b_50rounds.png'
$Md   = 'D:\LLM-Weight-Space-Programming\breakout-minatar\results\w32b_initial_task.md'
$Py   = 'D:\Anaconda\python.exe'
$Slides = 'D:\LLM-Weight-Space-Programming\breakout-minatar\slides'

$script:fail = 0

function Report([int]$no, [string]$name, [bool]$ok, [string]$detail) {
    if ($ok) {
        Write-Host ('[{0,2}] PASS  {1}' -f $no, $name)
    } else {
        Write-Host ('[{0,2}] FAIL  {1}  -> {2}' -f $no, $name, $detail)
        $script:fail++
    }
}

if (-not (Test-Path $Html)) {
    Write-Host "成品 HTML 不存在，无法验收：$Html"
    exit 1
}

# ---------- 1. 第 2.3 节已删除（「凭什么可信」不得出现在成品里） ----------
$n1 = @(Select-String -Path $Html -Pattern '凭什么可信').Count
Report 1 '删除 2.3 节（「凭什么可信」零命中）' ($n1 -eq 0) ("命中 $n1 处")

# ---------- 2. fig_wsp_map 引用已从页面移除 ----------
$n2 = @(Select-String -Path $Html -Pattern 'fig_wsp_map').Count
Report 2 '移除 fig_wsp_map 引用' ($n2 -eq 0) ("命中 $n2 处")

# ---------- 3. 折线图存在且被页面引用 ----------
$p3 = Test-Path $Png
$n3 = @(Select-String -Path $Html -Pattern 'fig_w32b_50rounds\.png').Count
Report 3 '折线图 PNG 存在且被页面引用' ($p3 -and ($n3 -ge 1)) ("PNG=$p3，HTML 引用 $n3 处")

# ---------- 4. 原 3.2/3.3/3.4 的三句话已随删节消失 ----------
$n4 = @(Select-String -Path $Html -Pattern '模型自己找到的第一个错误|先试错、再回到正确的方向|后 32 轮').Count
Report 4 '原 3.2–3.4 三节标题零命中' ($n4 -eq 0) ("命中 $n4 处")

# ---------- 5. 初始任务书已落盘原文，且页面引用它并保留「前向预算」 ----------
$p5 = Test-Path $Md
$n5a = @(Select-String -Path $Html -Pattern 'w32b_initial_task').Count
$n5b = @(Select-String -Path $Html -Pattern '前向预算').Count
Report 5 'w32b_initial_task.md 落盘且页面引用' ($p5 -and ($n5a -ge 1) -and ($n5b -ge 1)) `
    ("MD=$p5，页面引用 $n5a 处，前向预算 $n5b 处")

# ---------- 6. 动图实录仍在页面上 ----------
$n6 = @(Select-String -Path $Html -Pattern 'demo_breakout\.gif').Count
Report 6 '动图 demo_breakout.gif 保留' ($n6 -ge 1) ("命中 $n6 处")

# ---------- 7. 第三章编号顺延到位（3.4 在、3.7 不在） ----------
$n7a = @(Select-String -Path $Html -Pattern '<b>3\.4</b>').Count
$n7b = @(Select-String -Path $Html -Pattern '<b>3\.7</b>').Count
Report 7 '第三章编号顺延（3.4 在 / 3.7 无）' (($n7a -ge 1) -and ($n7b -eq 0)) `
    ("3.4 命中 $n7a 处，3.7 命中 $n7b 处")

# ---------- 8. 生成器重跑后成品 HTML 字节不变（幂等可复现） ----------
$m1 = (Get-FileHash $Html -Algorithm MD5).Hash
Push-Location $Slides
& $Py '..\code\build_slides.py' | Out-Host
$c8 = $LASTEXITCODE
Pop-Location
$m2 = (Get-FileHash $Html -Algorithm MD5).Hash
Report 8 'build_slides.py 重跑后 HTML md5 不变' (($m1 -eq $m2) -and ($c8 -eq 0)) `
    ("md5 前 $m1 / 后 $m2，生成器退出码 $c8")

# ---------- 9. 折线图脚本重跑后 PNG 字节不变 ----------
$p1 = (Get-FileHash $Png -Algorithm MD5).Hash
& $Py 'D:\LLM-Weight-Space-Programming\breakout-minatar\code\make_fig_line_chart.py' | Out-Host
$c9 = $LASTEXITCODE
$p2 = (Get-FileHash $Png -Algorithm MD5).Hash
Report 9 'make_fig_line_chart.py 重跑后 PNG md5 不变' (($p1 -eq $p2) -and ($c9 -eq 0)) `
    ("md5 前 $p1 / 后 $p2，绘图脚本退出码 $c9")

# ---------- 10. 工作区干净（.baton/ 不计） ----------
$dirty = @(git -C $Repo status --porcelain | Where-Object { $_ -notmatch '^\?\? \.baton/' })
Report 10 'git 工作区干净（.baton/ 除外）' ($dirty.Count -eq 0) ($dirty -join ' | ')

Write-Host ''
if ($script:fail -eq 0) {
    Write-Host '十条验收全部通过（exit 0）。'
    exit 0
}
Write-Host ("验收失败 {0} 条（exit 1）。" -f $script:fail)
exit 1
