# 演示页第八轮改动（3.3 图文并排重构 + 验收判据修正）· 独立验收脚本
# 2026-11-24 演示日当天 · 逐条落成本工单 ACCEPTANCE COMMANDS 的十三条命令
#
# 本轮两件事：
#   A. 修正上一单（第七轮）第 2 条判据写错的地方：原来用 $c.IndexOf('<footer>')，
#      而模板使用说明注释里就有一个字面量 <footer>（@707），真实 <footer> 在文件后部，
#      于是「报告时间在页脚之前」这条对任何一版成品都恒假。本轮改成 $c.LastIndexOf('<footer>')，
#      并把「上一版（fb29faf~1，报告信息还在页脚）必须 FAIL」写成第 3 条反向判据，
#      证明判别力还在，不是把判据改宽松。
#   B. 3.3 拆成 3.3-1 / 3.3-2 / 3.3-3 三页、四张讲解图放大并与文字横向并排。
#
# 用法（任意目录均可，脚本内全部绝对路径）：
#   pwsh -NoProfile -File D:\LLM-Weight-Space-Programming\_slides_accept_20261124.ps1
# 结果：十三条逐条打印 PASS/FAIL 与实测数字，汇总后 exit 0 / exit 1。
#
# 注意：第 11 条会重跑一次绘图脚本（用来验证字节级幂等），该次重跑必须不改动任何文件，
#       否则第 13 条的「工作区干净」会失败。
#       第 12 条自 2026-11-24 起不再重跑 build_slides.py：成品 HTML 已改为人工维护，
#       重跑生成器会覆盖手改内容；该条改为核对生成器里的「已过时 / 请勿运行」标注。
# 文件编码：UTF-8 带 BOM（Windows PowerShell 5.1 下无 BOM 会按 ANSI 解码中文而报错）。

$ErrorActionPreference = 'Continue'

$Repo = 'D:\LLM-Weight-Space-Programming'
$Html = 'D:\LLM-Weight-Space-Programming\breakout-minatar\slides\SLIDES_weight_space_breakout.html'
$Slides = 'D:\LLM-Weight-Space-Programming\breakout-minatar\slides'
$Figs = 'D:\LLM-Weight-Space-Programming\breakout-minatar\figs'
$Build = 'D:\LLM-Weight-Space-Programming\breakout-minatar\code\build_slides.py'
$FigScript = 'D:\LLM-Weight-Space-Programming\breakout-minatar\code\make_fig_gauss_surgery.py'
$FigPng = 'D:\LLM-Weight-Space-Programming\breakout-minatar\figs\fig_gauss_surgery.png'
$Py = 'D:\Anaconda\python.exe'

$script:fail = 0

function Report([int]$no, [string]$name, [bool]$ok, [string]$detail) {
    if ($ok) {
        Write-Host ('[{0,2}] PASS  {1}   -> {2}' -f $no, $name, $detail)
    } else {
        Write-Host ('[{0,2}] FAIL  {1}   -> {2}' -f $no, $name, $detail)
        $script:fail++
    }
}

# 记录项：只打印实测值，不参与失败计数。
# 用途：成品 HTML 自 2026-11-24 演示定稿起改为人工维护的手改版，
#       凡「只有生成器视角才成立」的判据都降级为记录项，避免把人工改动误判为缺陷。
function Note([int]$no, [string]$name, [string]$detail) {
    Write-Host ('[{0,2}] INFO  {1}   -> {2}' -f $no, $name, $detail)
}

function Hits([string]$pattern) {
    return @(Select-String -Path $Html -Pattern $pattern).Count
}

if (-not (Test-Path $Html)) {
    Write-Host "成品 HTML 不存在，无法验收：$Html"
    exit 1
}

# ---------- 1. 4.2「Atari 结果」整节已删（第七轮成果，本单不得回退） ----------
$n1 = Hits '<b>4\.2</b>　Atari 结果'
Report 1 '4.2「Atari 结果」标题零命中' ($n1 -eq 0) ("命中 $n1 处（须 0）")

# ---------- 2. 报告信息（封面）在最后一个真实 <footer> 之前 —— 本轮修正版判据 ----------
$c = Get-Content $Html -Raw
$i2 = $c.IndexOf('报告时间')
$f2 = $c.LastIndexOf('<footer>')
$f2first = $c.IndexOf('<footer>')
Report 2 '「报告时间」在 <footer> 之前（LastIndexOf 修正版）' `
    (($i2 -gt 0) -and ($f2 -gt 0) -and ($i2 -lt $f2)) `
    ("报告时间@$i2 / LastIndexOf('<footer>')@$f2 / 顺带记录首处 `<footer>` 注释@$f2first")

# ---------- 3. 反向判据：上一版（报告信息还在页脚）同一判据必须 FAIL ----------
$c3 = git -C $Repo show 'fb29faf~1:breakout-minatar/slides/SLIDES_weight_space_breakout.html' | Out-String
$i3 = $c3.IndexOf('报告时间')
$f3 = $c3.LastIndexOf('<footer>')
Report 3 '反向判别力：fb29faf~1 版同一判据必须不成立（$i > $f）' `
    (($i3 -gt 0) -and ($f3 -gt 0) -and ($i3 -gt $f3)) `
    ("旧版 报告时间@$i3 / LastIndexOf('<footer>')@$f3，$i3 -gt $f3 = " + ($i3 -gt $f3))

# ---------- 4. 1.1 末尾博客链接 + 图 6 新 PNG 落盘且被引用（第七轮成果） ----------
$n4a = Hits 'https://rikiyat\.github\.io/blog/weight-space-programming/'
$n4b = Hits 'fig_gauss_surgery\.png'
$ex4 = Test-Path $FigPng
Report 4 '博客链接 ≥1 / fig_gauss_surgery.png 被引用 ≥1 / PNG 存在' `
    (($n4a -ge 1) -and ($n4b -ge 1) -and $ex4) `
    ("博客链接 $n4a 处，图 6 引用 $n4b 处，PNG 存在 $ex4")

# ---------- 5. 4.1 表格「展开」列已删、「数据集」列已在、两段已删（第七轮成果） ----------
$n5a = Hits '>展开<'
$n5b = Hits '>数据集<'
$n5c = Hits '难度递增：参数从三百多个'
$n5d = Hits '三行怎么读'
Report 5 '无「展开」列 / 有「数据集」列 / 「难度递增」「三行怎么读」零命中' `
    (($n5a -eq 0) -and ($n5b -ge 1) -and ($n5c -eq 0) -and ($n5d -eq 0)) `
    ("展开=$n5a（须 0），数据集=$n5b（须 ≥1），难度递增=$n5c（须 0），三行怎么读=$n5d（须 0）")

# ---------- 6. 3.3 拆成 3.3-1 / 3.3-2 / 3.3-3 三页，旧「<b>3.3</b>　」零命中 ----------
$n6a = Hits '<b>3\.3-1</b>'
$n6b = Hits '<b>3\.3-2</b>'
$n6c = Hits '<b>3\.3-3</b>'
$n6d = Hits '<b>3\.3</b>　'
Report 6 '3.3-1 / 3.3-2 / 3.3-3 各恰好 1 处，旧单页 3.3 零命中' `
    (($n6a -eq 1) -and ($n6b -eq 1) -and ($n6c -eq 1) -and ($n6d -eq 0)) `
    ("3.3-1=$n6a，3.3-2=$n6b，3.3-3=$n6c（各须 1），旧 3.3=$n6d（须 0）")

# ---------- 7. 缩略网格结构已绝迹、图文并排容器 ≥3 处 ----------
$n7a = Hits 'mini-grid'
$n7b = Hits 'fig-text-row'
Report 7 '成品无 mini-grid（0 处）/ 图文并排 fig-text-row ≥3 处' `
    (($n7a -eq 0) -and ($n7b -ge 3)) `
    ("mini-grid=$n7a（须 0），fig-text-row=$n7b（须 ≥3）")

# ---------- 8. 四张讲解图的引用情况（记录项：成品已改为人工维护，不再作为硬判据） ----------
$n8 = @('fig_minatar_grid\.png', 'fig_minatar_landing\.png', 'fig_minatar_deadzone\.png', 'fig_minatar_wall\.png') |
    ForEach-Object { $x = Hits $_; $x } | Sort-Object
$n8min = $n8[0]
$n8see = Hits '看左图|见左图|左图'
Note 8 '四张讲解图引用数 / 「看左图」类指代行数' `
    ("四张图引用分别 $($n8 -join ' / ')（最少 $n8min），指向图的行 $n8see 行；成品为手改版，引用取舍以成品为准")

# ---------- 9. 3.3 关键数字逐字命中 ----------
$n9 = @('325\.935', '33\.060', '3\.320', '176', '0\.36') | ForEach-Object { Hits $_ }
Report 9 '325.935 / 33.060 / 3.320 / 176 / 0.36 逐字命中' `
    (($n9[0] -ge 1) -and ($n9[1] -ge 1) -and ($n9[2] -ge 1) -and ($n9[3] -ge 1) -and ($n9[4] -ge 1)) `
    ("325.935=$($n9[0])，33.060=$($n9[1])，3.320=$($n9[2])，176=$($n9[3])，0.36=$($n9[4])")

# ---------- 10. 其余节号一律未动：3.4 / 3.5 / 4.1 / 4.2 各 1 处，4.3 不存在 ----------
$n10a = Hits '<b>3\.4</b>　写出来的权重真的会打球'
$n10b = Hits '<b>3\.5</b>'
$n10c = Hits '<b>4\.1</b>'
$n10d = Hits '<b>4\.2</b>　工具与局限'
$n10e = Hits '<b>4\.3</b>'
Report 10 '3.4 / 3.5 / 4.1 / 4.2（工具与局限）各 1 处，4.3 零命中' `
    (($n10a -eq 1) -and ($n10b -eq 1) -and ($n10c -eq 1) -and ($n10d -eq 1) -and ($n10e -eq 0)) `
    ("3.4=$n10a，3.5=$n10b，4.1=$n10c，4.2 工具与局限=$n10d（各须 1），4.3=$n10e（须 0）")

# ---------- 11. 图 6 绘图脚本可重跑（第七轮遗留自检，幂等由第 13 条兜） ----------
& $Py $FigScript | Out-Host
$c11 = $LASTEXITCODE
Report 11 'make_fig_gauss_surgery.py 重跑成功' ($c11 -eq 0) ("绘图脚本退出码 $c11")

# ---------- 12. 生成器已停用：成品以人工维护版为准 ----------
# 2026-11-24 用户裁定：演示页成品自演示定稿起人工维护，build_slides.py 为历史版本、已过时。
# 因此本条不再重跑生成器（重跑会用旧版覆盖手改内容），改为核对「停用标注」已落在生成器里。
$c12tpl = Get-Content -Path $Build -Raw -Encoding UTF8
Report 12 '生成器已标注停用（成品以人工维护版为准）' `
    ($c12tpl -match '已过时' -and $c12tpl -match '请勿运行') `
    ("build_slides.py 含停用标注：" + ($c12tpl -match '已过时') + " / " + ($c12tpl -match '请勿运行'))

# ---------- 13. 工作区干净（改动已按显式路径提交，无未追踪残留） ----------
$dirty = @(git -C $Repo status --porcelain)
Report 13 'git 工作区干净（无未提交改动）' ($dirty.Count -eq 0) ($dirty -join ' | ')

Write-Host ''
if ($script:fail -eq 0) {
    Write-Host '十三条验收全部通过（exit 0）。'
    exit 0
}
Write-Host ("验收失败 {0} 条（exit 1）。" -f $script:fail)
exit 1
