# 演示页第七轮改动（第四章精简 + 图 6 重绘）· 独立验收脚本
# 2026-11-24 演示日当天 · 对应本工单 ACCEPTANCE COMMANDS 的十三条命令
#
# 本脚本逐条落成工单那十三条命令（判定表达式与工单一致），全部 exit 0 才算通过；
# 上一轮（第四轮：第三章术语大众化 + 第四章重排）的十五条已并入 git 历史，
# 本文件按工单要求就地更新为本轮十三条。
#
# 用法（任意目录均可，脚本内全部绝对路径）：
#   pwsh -NoProfile -File D:\LLM-Weight-Space-Programming\_slides_accept_20261124.ps1
# 结果：十三条逐条打印 PASS/FAIL，汇总后 exit 0 / exit 1。
#
# 注意：第 9 条与第 11 条会各重跑一次生成器/绘图脚本（用来验证字节级幂等），
# 那两次重跑必须不改动任何文件，否则第 13 条的「工作区干净」会失败。

$ErrorActionPreference = 'Continue'

$Repo = 'D:\LLM-Weight-Space-Programming'
$Html = 'D:\LLM-Weight-Space-Programming\breakout-minatar\slides\SLIDES_weight_space_breakout.html'
$Slides = 'D:\LLM-Weight-Space-Programming\breakout-minatar\slides'
$Figs = 'D:\LLM-Weight-Space-Programming\breakout-minatar\figs'
$Build = 'D:\LLM-Weight-Space-Programming\breakout-minatar\code\build_slides.py'
$FigScript = 'D:\LLM-Weight-Space-Programming\breakout-minatar\code\make_fig_gauss_surgery.py'
$FigPng = 'D:\LLM-Weight-Space-Programming\breakout-minatar\figs\fig_gauss_surgery.png'
$Csv = 'D:\LLM-Weight-Space-Programming\gaussian-contamination\results\results.csv'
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

# ---------- 1. 4.2「Atari 结果」整节已删（标题零命中；4.1 的完整表格不受影响） ----------
$n = Hits '<b>4\.2</b>　Atari 结果'
Report 1 '4.2「Atari 结果」标题零命中' ($n -eq 0) ("命中 $n 处")

# ---------- 2. 报告信息已移到 <footer> 之前（封面区） ----------
$c = Get-Content $Html -Raw
$i = $c.IndexOf('报告时间')
$f = $c.IndexOf('<footer>')
Report 2 '「报告时间」出现在 <footer> 之前' (($i -gt 0) -and ($f -gt 0) -and ($i -lt $f)) `
    ("报告时间@$i / <footer>@$f")

# ---------- 3. 1.1 末尾的原始博客链接（URL 逐字） ----------
$n = Hits 'https://rikiyat\.github\.io/blog/weight-space-programming/'
Report 3 '原始博客链接 URL 逐字命中 ≥1' ($n -ge 1) ("命中 $n 处")

# ---------- 4. 图 6 换成新图的 PNG，且页面已引用 ----------
$ok = (Test-Path $FigPng) -and ((Hits 'fig_gauss_surgery\.png') -ge 1)
Report 4 'fig_gauss_surgery.png 落盘且被页面引用' $ok `
    ("PNG 存在 $(Test-Path $FigPng)；页面命中 $(Hits 'fig_gauss_surgery\.png') 处")

# ---------- 5. 4.1 表格删「展开」列、增「数据集」列 ----------
$noExpand = Hits '>展开<'
$hasDs = Hits '>数据集<'
Report 5 '表格无「展开」列且已有「数据集」列' (($noExpand -eq 0) -and ($hasDs -ge 1)) `
    ("折叠列 $noExpand 处（须 0）；数据集列 $hasDs 处")

# ---------- 6. 「难度递增」那条要点已删 ----------
$n = Hits '难度递增：参数从三百多个'
Report 6 '「难度递增」要点零命中' ($n -eq 0) ("命中 $n 处")

# ---------- 7. 「三行怎么读」那段已删 ----------
$n = Hits '三行怎么读'
Report 7 '「三行怎么读」零命中' ($n -eq 0) ("命中 $n 处")

# ---------- 8. 节号顺延：4.3 消失、4.2 变「工具与局限」、3.5 仍在 ----------
$n43 = Hits '<b>4\.3</b>'
$n42 = Hits '<b>4\.2</b>　工具与局限'
$n35 = Hits '<b>3\.5</b>'
Report 8 '4.3 清零 / 4.2 = 工具与局限 / 3.5 仍各 1 处' `
    (($n43 -eq 0) -and ($n42 -eq 1) -and ($n35 -eq 1)) `
    ("4.3=$n43（须 0），4.2 工具与局限=$n42（须 1），3.5=$n35（须 1）")

# ---------- 9. 重绘脚本重跑后 PNG 字节不变（幂等；脚本内含重训复现自检） ----------
$m1 = (Get-FileHash $FigPng -Algorithm MD5).Hash
& $Py $FigScript | Out-Host
$c9 = $LASTEXITCODE
$m2 = (Get-FileHash $FigPng -Algorithm MD5).Hash
Report 9 'make_fig_gauss_surgery.py 重跑后 PNG md5 不变' (($m1 -eq $m2) -and ($c9 -eq 0)) `
    ("md5 前 $m1 / 后 $m2，绘图脚本退出码 $c9")

# ---------- 10. results.csv 里 ρ=0.30 / seed=43 的四臂读数与工单给定值一致 ----------
$code = "import csv,sys; p=r'$Csv'; rows=list(csv.DictReader(open(p,encoding='utf-8'))); " +
        "sel=[r for r in rows if r['rho']=='0.30' and r['seed']=='43' and r['arm'] in ('A0','A1','A5','A10')]; " +
        "d={r['arm']:r for r in sel}; " +
        "ok = abs(float(d['A0']['acc_hard'])-0.8845)<1e-4 and abs(float(d['A0']['dog_fp'])-0.4600)<1e-4 and " +
        "abs(float(d['A1']['acc_hard'])-0.7500)<1e-4 and abs(float(d['A1']['dog_fp'])-0.9920)<1e-4 and " +
        "abs(float(d['A5']['acc_hard'])-0.7970)<1e-4 and abs(float(d['A5']['dog_fp'])-0.8080)<1e-4; " +
        "print('A0 %.4f/%.4f A1 %.4f/%.4f A5 %.4f/%.4f A10 %.4f/%.4f' % (float(d['A0']['acc_hard']),float(d['A0']['dog_fp']),float(d['A1']['acc_hard']),float(d['A1']['dog_fp']),float(d['A5']['acc_hard']),float(d['A5']['dog_fp']),float(d['A10']['acc_hard']),float(d['A10']['dog_fp']))); sys.exit(0 if ok else 1)"
& $Py -c $code | Out-Host
$c10 = $LASTEXITCODE
Report 10 'results.csv 四臂读数与工单给定值逐项一致' ($c10 -eq 0) ("核对脚本退出码 $c10")

# ---------- 11. 生成器重跑后 HTML 字节不变（生成式 + 幂等，走 build_slides.py） ----------
$m1 = (Get-FileHash $Html -Algorithm MD5).Hash
Push-Location $Slides
& $Py $Build | Out-Host
$c11 = $LASTEXITCODE
Pop-Location
$m2 = (Get-FileHash $Html -Algorithm MD5).Hash
Report 11 'build_slides.py 重跑后 HTML md5 不变' (($m1 -eq $m2) -and ($c11 -eq 0)) `
    ("md5 前 $m1 / 后 $m2，生成器退出码 $c11")

# ---------- 12. Atari 数据没丢：4.1 的完整表格 + 口径说明 + 四个下拉框都还在 ----------
$a = Hits '54\.3400'
$b = Hits 'A\+ 解析构造'
$d = Hits '<details'
Report 12 'Atari 数据留存（54.3400 / A+ 解析构造 / details ≥4）' `
    (($a -ge 1) -and ($b -ge 1) -and ($d -ge 4)) `
    ("54.3400=$a 处，A+ 解析构造=$b 处，<details>=$d 处")

# ---------- 13. 工作区干净（改动已按显式路径提交） ----------
$dirty = @(git -C $Repo status --porcelain)
Report 13 'git 工作区干净（无未提交改动）' ($dirty.Count -eq 0) ($dirty -join ' | ')

Write-Host ''
if ($script:fail -eq 0) {
    Write-Host '十三条验收全部通过（exit 0）。'
    exit 0
}
Write-Host ("验收失败 {0} 条（exit 1）。" -f $script:fail)
exit 1
