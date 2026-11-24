# 演示页第四轮改动（第三章术语大众化 + 第四章重排）· 独立验收脚本
# 2026-11-24 演示日当天 · 对应工单 972e4b741b1e282026a3c4205c69b808 的 ACCEPTANCE COMMANDS 十五条
#
# 本脚本逐条落成工单那十五条命令（判定表达式与工单一致），全部 exit 0 才算通过；
# 上一轮（第二轮 w128b 主角版）的十三条已并入 git 历史，本文件按工单要求就地更新为本轮十五条。
#
# 用法（任意目录均可，脚本内全部绝对路径）：
#   pwsh -NoProfile -File D:\LLM-Weight-Space-Programming\_slides_accept_20261124.ps1
# 结果：十五条逐条打印 PASS/FAIL，汇总后 exit 0 / exit 1。

$ErrorActionPreference = 'Continue'

$Repo = 'D:\LLM-Weight-Space-Programming'
$Html = 'D:\LLM-Weight-Space-Programming\breakout-minatar\slides\SLIDES_weight_space_breakout.html'
$Slides = 'D:\LLM-Weight-Space-Programming\breakout-minatar\slides'
$Figs = 'D:\LLM-Weight-Space-Programming\breakout-minatar\figs'
$Build = 'D:\LLM-Weight-Space-Programming\breakout-minatar\code\build_slides.py'
$Illus = 'D:\LLM-Weight-Space-Programming\breakout-minatar\code\make_minatar_illustrations.py'
$Py = 'D:\Anaconda\python.exe'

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

# ---------- 1. 3.3 的标题是「关键几轮：模型在想什么」（A1 换序） ----------
$line = (Select-String -Path $Html -Pattern '<b>3\.3</b>').Line
Report 1 '3.3 = 关键几轮：模型在想什么' ($line -match '模型在想什么') ("命中行：$line")

# ---------- 2. 3.4 的标题是「写出来的权重真的会打球」（A1 换序） ----------
$line = (Select-String -Path $Html -Pattern '<b>3\.4</b>').Line
Report 2 '3.4 = 写出来的权重真的会打球' ($line -match '会打球') ("命中行：$line")

# ---------- 3. A2：来源说明整句已删（全篇不得残留） ----------
$n = Hits '不是事后给模型补的内心独白'
Report 3 '「不是事后给模型补的内心独白」零命中' ($n -eq 0) ("命中 $n 处")

# ---------- 4. A4：四张 MinAtar 讲解图已落盘 ----------
$paths = @(
    (Join-Path $Figs 'fig_minatar_grid.png'),
    (Join-Path $Figs 'fig_minatar_wall.png'),
    (Join-Path $Figs 'fig_minatar_landing.png'),
    (Join-Path $Figs 'fig_minatar_deadzone.png')
)
$missing = @($paths | Where-Object { -not (Test-Path $_) })
Report 4 '四张讲解图 PNG 均已落盘' ($missing.Count -eq 0) ($missing -join ' ; ')

# ---------- 5. A4：四张图都被页面引用 ----------
$n = Hits 'fig_minatar_grid\.png|fig_minatar_wall\.png|fig_minatar_landing\.png|fig_minatar_deadzone\.png'
Report 5 '页面引用四张讲解图（≥4 行）' ($n -ge 4) ("命中 $n 行")

# ---------- 6. A3：游戏语言术语已写进页面 ----------
$a = Hits '最左边'
$b = Hits '撞墙'
Report 6 '术语改写到位（最左边 / 撞墙）' (($a -ge 1) -and ($b -ge 1)) ("最左边 $a 处，撞墙 $b 处")

# ---------- 7. B2：4.5「复现入口」整节已删（全篇不得残留） ----------
$n = Hits '复现入口'
Report 7 '「复现入口」零命中' ($n -eq 0) ("命中 $n 处")

# ---------- 8. B5：4.8「AI 使用声明」整节已删 ----------
$n = Hits 'AI 使用声明'
Report 8 '「AI 使用声明」零命中' ($n -eq 0) ("命中 $n 处")

# ---------- 9. B3：4.2 / 4.3 两节标题已删 ----------
$n = Hits '结果：一次成功，两次失败|三张图看清三次诊断'
Report 9 '原 4.2 / 4.3 标题零命中' ($n -eq 0) ("命中 $n 处")

# ---------- 10. B3/B4：4.1 的四个原生下拉框 ----------
$n = Hits '<details'
Report 10 '4.1 下拉框 ≥4（三个案例 + Atari 完整表）' ($n -ge 4) ("命中 $n 行")

# ---------- 11. B1：PPO 四行关键读数在页面上 ----------
$bad = @()
foreach ($k in @('54\.3400', '44\.2630', '49\.3220', '47\.0160')) {
    if ((Hits $k) -lt 1) { $bad += "$k=0" }
}
Report 11 'PPO 读数齐全（54.3400 / 44.2630 / 49.3220 / 47.0160）' ($bad.Count -eq 0) ($bad -join '，')

# ---------- 12. B6：第四章只剩 4.1–4.3 ----------
$n41 = Hits '<b>4\.1</b>'
$gone = @()
foreach ($k in @('4\.4', '4\.5', '4\.6', '4\.7', '4\.8')) {
    $c = Hits "<b>$k</b>"
    if ($c -ne 0) { $gone += "$k=$c" }
}
Report 12 '第四章 4.1 在、4.4–4.8 全部清零' (($n41 -ge 1) -and ($gone.Count -eq 0)) ("4.1=$n41；残留：$($gone -join ' ')")

# ---------- 13. 生成器重跑后 HTML 字节不变（生成式 + 幂等） ----------
$m1 = (Get-FileHash $Html -Algorithm MD5).Hash
Push-Location $Slides
& $Py $Build | Out-Host
$c13 = $LASTEXITCODE
Pop-Location
$m2 = (Get-FileHash $Html -Algorithm MD5).Hash
Report 13 'build_slides.py 重跑后 HTML md5 不变' (($m1 -eq $m2) -and ($c13 -eq 0)) `
    ("md5 前 $m1 / 后 $m2，生成器退出码 $c13")

# ---------- 14. 讲解图脚本重跑后 PNG 字节不变（幂等） ----------
$p1 = (Get-FileHash (Join-Path $Figs 'fig_minatar_grid.png') -Algorithm MD5).Hash
& $Py $Illus | Out-Host
$c14 = $LASTEXITCODE
$p2 = (Get-FileHash (Join-Path $Figs 'fig_minatar_grid.png') -Algorithm MD5).Hash
Report 14 'make_minatar_illustrations.py 重跑后 PNG md5 不变' (($p1 -eq $p2) -and ($c14 -eq 0)) `
    ("md5 前 $p1 / 后 $p2，绘图脚本退出码 $c14")

# ---------- 15. 工作区干净（改动已按显式路径提交） ----------
$dirty = @(git -C $Repo status --porcelain)
Report 15 'git 工作区干净（无未提交改动）' ($dirty.Count -eq 0) ($dirty -join ' | ')

Write-Host ''
if ($script:fail -eq 0) {
    Write-Host '十五条验收全部通过（exit 0）。'
    exit 0
}
Write-Host ("验收失败 {0} 条（exit 1）。" -f $script:fail)
exit 1
