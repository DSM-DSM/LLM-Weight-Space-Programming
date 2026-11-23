# 演示页第二轮五处改动（w128b 主角版）· 独立验收脚本（2026-11-24 演示日当天）
#
# 对应工单 c3ef6e9c261a3305b9b9cd6af193cbd1 的 ACCEPTANCE COMMANDS 十三条。
# 与 _slides_accept_20261123.ps1 并存（旧脚本不改不删），只验收本轮五处改动：
#   一、删 1.2 节（原 1.3 / 1.4 顺延为 1.2 / 1.3）
#   二、3.1 精简为 w128b 会话任务书八条并卡片组件化（.info-grid / .info-card）
#   三、3.2 折线图换 w128b 50 轮轨迹 + 严格同配置 PPO 蓝色虚线（20.12）
#   四、3.3 之后新增「关键几轮：模型在想什么」
#   五、原 3.4–3.6 三节替换为一节「汇总：一亿步 PPO vs LLM 直写」
# 全篇最终结构：1.1–1.3 / 2.1–2.2 / 3.1–3.5 / 4.1–4.8 共 18 节。
#
# 用法（仓库根或任意目录均可，脚本内全部用绝对路径）：
#   pwsh -NoProfile -File D:\LLM-Weight-Space-Programming\_slides_accept_20261124.ps1
# 结果：十三条全部通过 exit 0；任何一条失败逐条打印 FAIL 原因并 exit 1。
# 说明：工单命令是「每条一个 if … exit 0 / exit 1」，脚本里落成「每条一条判定 + 汇总 exit」，
#       判定表达式与工单命令逐字对应（第 11、12 条额外要求生成器 / 绘图脚本退出码为 0）。

$ErrorActionPreference = 'Continue'

$Repo = 'D:\LLM-Weight-Space-Programming'
$Html = 'D:\LLM-Weight-Space-Programming\breakout-minatar\slides\SLIDES_weight_space_breakout.html'
$Png = 'D:\LLM-Weight-Space-Programming\breakout-minatar\figs\fig_w128b_50rounds.png'
$Md = 'D:\LLM-Weight-Space-Programming\breakout-minatar\results\w128b_initial_task.md'
$FigScript = 'D:\LLM-Weight-Space-Programming\breakout-minatar\code\make_fig_line_chart.py'
$Py = 'D:\Anaconda\python.exe'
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

function Hits([string]$pattern) {
    return @(Select-String -Path $Html -Pattern $pattern).Count
}

if (-not (Test-Path $Html)) {
    Write-Host "成品 HTML 不存在，无法验收：$Html"
    exit 1
}

# ---------- 1. 改动一：1.2 节「计算问题与开销」整节已删 ----------
$n = Hits '计算问题与开销'
Report 1 '删除 1.2 节（「计算问题与开销」零命中）' ($n -eq 0) ("命中 $n 处")

# ---------- 2. 改动二：w32b 相关引用全部清零 ----------
$n = Hits 'w32b_initial_task|拿到这份任务书之后|fig_w32b'
Report 2 'w32b_initial_task / 成功框 / fig_w32b 引用清零' ($n -eq 0) ("命中 $n 处")

# ---------- 3. 改动二：3.1 卡片组件化（.info-card 在、任务定位在、硬纪律在） ----------
$c = Hits 'info-card'
$a = Hits '任务定位'
$b = Hits '硬纪律'
Report 3 '3.1 卡片组件化（info-card / 任务定位 / 硬纪律）' `
    (($c -ge 1) -and ($a -ge 1) -and ($b -ge 1)) ("info-card $c 处，任务定位 $a 处，硬纪律 $b 处")

# ---------- 4. 改动三：同配置 PPO 20.12 写进页面 ----------
$x = Hits '20\.12'
$y = Hits '同配置'
Report 4 '同配置 PPO 参照值 20.12 在页面上' (($x -ge 1) -and ($y -ge 1)) `
    ("20.12 命中 $x 处，同配置 命中 $y 处")

# ---------- 5. 改动三：新图存在且被页面引用 ----------
$p = Test-Path $Png
$n = Hits 'fig_w128b_50rounds\.png'
Report 5 'fig_w128b_50rounds.png 存在且被页面引用' ($p -and ($n -ge 1)) `
    ("PNG=$p，HTML 引用 $n 处")

# ---------- 6. 改动五：原 3.4–3.6 三节标题已消失 ----------
$n = Hits '四格表与置信区间|噪声带与触顶贡献|同一容量内的消融'
Report 6 '原 3.4–3.6 三节标题零命中' ($n -eq 0) ("命中 $n 处")

# ---------- 7. 改动五：汇总大表的六个关键读数都在页面上 ----------
$keys = @('0\.512', '2\.030', '119\.176', '349\.288', '25\.883', '47\.42')
$bad = @()
foreach ($k in $keys) {
    $c = Hits $k
    if ($c -lt 1) { $bad += "$k=0" }
}
Report 7 '汇总大表六个读数齐全（0.512 / 2.030 / 119.176 / 349.288 / 25.883 / 47.42）' `
    ($bad.Count -eq 0) ($bad -join '，')

# ---------- 8. 改动四：3.4 认识论关键词（诊断 / 消融 / 合取） ----------
$a = Hits '诊断'
$b = Hits '消融'
$c = Hits '合取'
Report 8 '3.4 关键轮文字齐全（诊断 / 消融 / 合取）' `
    (($a -ge 1) -and ($b -ge 1) -and ($c -ge 1)) ("诊断 $a 处，消融 $b 处，合取 $c 处")

# ---------- 9. 全篇编号：1.3 在 / 1.4 无 / 3.5 在 / 3.6 无 / 3.7 无 ----------
$n13 = Hits '<b>1\.3</b>'
$n14 = Hits '<b>1\.4</b>'
$n35 = Hits '<b>3\.5</b>'
$n36 = Hits '<b>3\.6</b>'
$n37 = Hits '<b>3\.7</b>'
Report 9 '编号顺延（1.3 在 / 1.4 无 / 3.5 在 / 3.6 无 / 3.7 无）' `
    (($n13 -ge 1) -and ($n14 -eq 0) -and ($n35 -ge 1) -and ($n36 -eq 0) -and ($n37 -eq 0)) `
    ("1.3=$n13 1.4=$n14 3.5=$n35 3.6=$n36 3.7=$n37")

# ---------- 10. 3.3 的动图实录仍在 ----------
$n = Hits 'demo_breakout\.gif'
Report 10 '动图 demo_breakout.gif 保留' ($n -ge 1) ("命中 $n 处")

# ---------- 11. 生成器重跑后 HTML 字节不变（生成式 + 幂等） ----------
$m1 = (Get-FileHash $Html -Algorithm MD5).Hash
Push-Location $Slides
& $Py '..\code\build_slides.py' | Out-Host
$c11 = $LASTEXITCODE
Pop-Location
$m2 = (Get-FileHash $Html -Algorithm MD5).Hash
Report 11 'build_slides.py 重跑后 HTML md5 不变' (($m1 -eq $m2) -and ($c11 -eq 0)) `
    ("md5 前 $m1 / 后 $m2，生成器退出码 $c11")

# ---------- 12. 绘图脚本重跑后 PNG 字节不变（幂等） ----------
$p1 = (Get-FileHash $Png -Algorithm MD5).Hash
& $Py $FigScript | Out-Host
$c12 = $LASTEXITCODE
$p2 = (Get-FileHash $Png -Algorithm MD5).Hash
Report 12 'make_fig_line_chart.py 重跑后 PNG md5 不变' (($p1 -eq $p2) -and ($c12 -eq 0)) `
    ("md5 前 $p1 / 后 $p2，绘图脚本退出码 $c12")

# ---------- 13. 工作区干净（改动已按显式路径提交） ----------
$dirty = @(git -C $Repo status --porcelain)
Report 13 'git 工作区干净（无未提交改动）' ($dirty.Count -eq 0) ($dirty -join ' | ')

# ---------- 附：w128b_initial_task.md 落盘（工单要求交付的证据文件之一） ----------
$pk = Test-Path $Md
if (-not $pk) {
    Write-Host ('[附] FAIL  w128b_initial_task.md 未落盘 -> ' + $Md)
    $script:fail++
} else {
    $head = (Select-String -Path $Md -Pattern '079b1494d4e1774f5a649f121c0a5703').Count
    $size = (Get-Item $Md).Length
    Write-Host ('[附] PASS  w128b_initial_task.md 已落盘（工单号命中 {0} 处，{1} 字节）' -f $head, $size)
}

Write-Host ''
if ($script:fail -eq 0) {
    Write-Host '十三条验收全部通过（exit 0）。'
    exit 0
}
Write-Host ("验收失败 {0} 条（exit 1）。" -f $script:fail)
exit 1
