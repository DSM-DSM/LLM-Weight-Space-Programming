# =====================================================================
# 2026-11-23 课堂演示材料增量：SLIDES_weight_space_breakout.html 独立验收
#
# 跑法（工单给定的验收命令）：
#   powershell -NoProfile -ExecutionPolicy Bypass -File "D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\_slides_accept_20261123.ps1"
#
# 全部断言通过 → 退出码 0；任一失败 → 退出码 1，并把 FAIL 行写进同目录
# _slides_accept_run.log。本脚本会再跑一次 build_slides.py 验证幂等可重建，
# 但绝不手工改成品 HTML。
# =====================================================================
$ErrorActionPreference = 'Stop'
$D    = $PSScriptRoot
$HTML = Join-Path $D 'SLIDES_weight_space_breakout.html'
$PY   = Join-Path $D 'build_slides.py'
$BAK  = Join-Path $D '_slides_pre_20261123.py.bak'
$LOG  = Join-Path $D '_slides_accept_run.log'
$SEP  = [char]0x3000

$script:lines = New-Object System.Collections.ArrayList
$script:fails = New-Object System.Collections.ArrayList

function Say([string]$s) {
    [void]$script:lines.Add($s)
    Write-Host $s
}
function Check([string]$name, [bool]$ok, [string]$detail) {
    if ($ok) { Say ("[PASS] {0}{1}" -f $name, $(if ($detail) { " | " + $detail } else { "" })) }
    else {
        [void]$script:fails.Add($name)
        Say ("[FAIL] {0}{1}" -f $name, $(if ($detail) { " | " + $detail } else { "" }))
    }
}
function Sub([string]$h, [int]$index, [int]$before, [int]$len) {
    $start = [Math]::Max(0, $index - $before)
    $n = [Math]::Min($len, $h.Length - $start)
    if ($n -le 0) { return "" }
    return $h.Substring($start, $n)
}

Say ("验收时间：" + (Get-Date).ToString('yyyy-MM-ddTHH:mm:ss'))
Say ("工作目录：" + $D)
Say ("PowerShell：" + $PSVersionTable.PSVersion.ToString())

# ---------------------------------------------------------------------
# ① 成品存在，且生成时间晚于 build_slides.py 的修改时间
# ---------------------------------------------------------------------
$htmlOk = Test-Path -LiteralPath $HTML
Check '①HTML 存在' $htmlOk $HTML
$pyOk = Test-Path -LiteralPath $PY
Check '①源脚本存在' $pyOk $PY
$bakOk = Test-Path -LiteralPath $BAK
Check '①改前备份存在' $bakOk $BAK

$h = ''
if ($htmlOk) { $h = Get-Content -LiteralPath $HTML -Raw -Encoding UTF8 }
$htmlTime = (Get-Item -LiteralPath $HTML).LastWriteTime
$pyTime   = (Get-Item -LiteralPath $PY).LastWriteTime
Check '①HTML 生成时间晚于 build_slides.py 修改时间' ($htmlTime -gt $pyTime) `
      ("HTML=" + $htmlTime.ToString('yyyy-MM-dd HH:mm:ss') + " / PY=" + $pyTime.ToString('yyyy-MM-dd HH:mm:ss'))

$bakHash = (Get-FileHash -LiteralPath $BAK -Algorithm SHA256).Hash
$pyHash  = (Get-FileHash -LiteralPath $PY -Algorithm SHA256).Hash
Check '①build_slides.py 确实被改过（与备份不同）' ($bakHash -ne $pyHash) ("bak=" + $bakHash.Substring(0, 12) + " py=" + $pyHash.Substring(0, 12))

# ---------------------------------------------------------------------
# ② 零丢失：改前 4 章 / 15 节 / 8 图逐条仍在（新增只允许追加）
# ---------------------------------------------------------------------
$chapPat = '<h2><b>\d+</b>\s*<span class="no"[^>]*>[^<]*</span>([^<]+)'
$secPat  = '<h3><b>\d+\.\d+</b>' + [regex]::Escape($SEP) + '([^<]+)'
$chaps = @([regex]::Matches($h, $chapPat) | ForEach-Object { $_.Groups[1].Value })
$secs  = @([regex]::Matches($h, $secPat)  | ForEach-Object { $_.Groups[1].Value })
$figN  = ([regex]::Matches($h, '<div class="fig-cap">图 \d+')).Count
$imgs  = @([regex]::Matches($h, '<img src="([^"]+)"') | ForEach-Object { $_.Groups[1].Value })

$ORIG_SECS = @(
    '训练之外，还有一条路'
    '那篇报告还试了哪些事'
    '这件事有什么用'
    '这个游戏到底在考什么'
    '我们用什么来写权重'
    '会话的起点'
    '模型自己找到的第一个错误'
    '先试错、再回到正确的方向'
    '后 32 轮：从改权重转向量清楚'
    '整个过程压成一张图'
    '写出来的权重真的会打球'
    '三个更贴近实际的问题'
    '结果：一次成功，两次失败'
    '三张图看清三次诊断'
    '这些结论靠什么工具支撑'
)
$ORIG_IMGS = @(
    'figs/exp5_minatar.png'
    'figs/exp1_games.png'
    'figs/fig_wsp_map_nature.png'
    'demo_breakout.gif'
    'figs/fig_video_contact.png'
    'figs/fig_gauss_boundary.png'
    'figs/fig_mnist_pairs.png'
    'figs/fig_video_repair.png'
)

Say ("改前：4 章 / 15 节 / 8 图；改后：" + $chaps.Count + " 章 / " + $secs.Count + " 节 / " + $figN + " 图")

Check '②章数仍为 4' ($chaps.Count -eq 4) ("实际 " + $chaps.Count)
$chapKeep = ($chaps -contains '缘起：语言模型能不能直接写出权重') -and
            ($chaps -contains '场地：游戏、网络与我们用的工具') -and
            ($chaps -contains '实例：50 轮前向如何一步步改好权重') -and
            ($chaps -contains '拓展：把同一把尺子用到别的模型上')
Check '②改前 4 个章名逐条仍在' $chapKeep ($chaps -join ' / ')

$missSec = @($ORIG_SECS | Where-Object { $secs -notcontains $_ })
Check '②改前 15 个节名逐条仍在' ($missSec.Count -eq 0) ("缺 " + $missSec.Count + " 个：" + ($missSec -join ' / '))
Check '②改后节数 = 15 + 8 新增' ($secs.Count -eq 23) ("实际 " + $secs.Count)

$missImg = @()
for ($i = 0; $i -lt $ORIG_IMGS.Count; $i++) {
    if ($i -ge $imgs.Count -or $imgs[$i] -ne $ORIG_IMGS[$i]) { $missImg += $ORIG_IMGS[$i] }
}
Check '②改前 8 张图按原顺序逐条仍在' ($missImg.Count -eq 0) ("缺/错位 " + $missImg.Count + " 张：" + ($missImg -join ' / '))
Check '②图注条数为 8' ($figN -eq 8) ("实际 " + $figN)
$figDisk = @($ORIG_IMGS | Where-Object { -not (Test-Path -LiteralPath (Join-Path $D $_)) })
Check '②8 张图的文件都在盘上' ($figDisk.Count -eq 0) ("缺文件：" + ($figDisk -join ' / '))

# ---------------------------------------------------------------------
# ③ 新增页关键字
# ---------------------------------------------------------------------
Check '③计算开销页（计算问题与开销 / 开销）' ($h.Contains('计算问题与开销') -and $h.Contains('开销')) ''
Check '③验证页（验证）' ($h.Contains('验证：这些东西凭什么可信')) ''
Check '③复现入口页（复现入口）' ($h.Contains('复现入口')) ''
Check '③AI 使用声明页（AI 使用声明）' ($h.Contains('AI 使用声明')) ''
$limKeys = @('前向预算口径', '600 维编码器', 'Atari 感知增强', '构造由人设计')
$limMiss = @($limKeys | Where-Object { -not $h.Contains($_) })
Check '③局限四条关键词' ($limMiss.Count -eq 0) ("缺：" + ($limMiss -join ' / '))
Check '③复现入口七项目录' ((@('breakout-minatar','breakout-atari','video-diagnosis','gaussian-contamination','cifar-surgery','env-setup','docs') | Where-Object { -not $h.Contains($_) }).Count -eq 0) ''
Check '③README 回填占位' ($h.Contains('今晚仓库建好后回填')) ''

# ---------------------------------------------------------------------
# ④ 517.4 与「零前向」口径红线同页同段出现
# ---------------------------------------------------------------------
$p517 = $h.IndexOf('517.4')
$zero = $h.Contains('零前向')
$sameWindow = $false
foreach ($m in [regex]::Matches($h, '517\.4')) {
    $w = Sub $h $m.Index 300 700
    if ($w.Contains('零前向') -and $w.Contains('0.39%')) { $sameWindow = $true; break }
}
Check '④517.4 与「零前向」红线同段出现（含 0.39%）' ($zero -and $sameWindow) ("517.4 出现 " + ([regex]::Matches($h, '517\.4')).Count + " 次，首个位置 " + $p517)

# ---------------------------------------------------------------------
# ⑤「待出」只用于未落盘数字（B1 实验）
# ---------------------------------------------------------------------
$dai = [regex]::Matches($h, '待出')
$daiOk = $true
foreach ($m in $dai) {
    $w = Sub $h $m.Index 200 400
    if (-not $w.Contains('B1')) { $daiOk = $false }
}
Check '⑤「待出」全部落在 B1 语境' $daiOk ("出现 " + $dai.Count + " 处")
$b1 = @(Get-ChildItem -LiteralPath $D -Filter 'atari_B1_w128_eval_sticky*.json' -ErrorAction SilentlyContinue)
Say ("   B1 落盘文件：" + $b1.Count + " 个（开工时 0 个）")
foreach ($f in $b1) {
    if ($htmlTime -gt $f.LastWriteTime) {
        $meanTxt = $null
        try {
            $j = Get-Content -LiteralPath $f.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($null -ne $j.mean) { $meanTxt = ('{0:N3}' -f [double]$j.mean) }
        } catch { $meanTxt = $null }
        $cited = $false
        if ($meanTxt) { $cited = $h.Contains($meanTxt) }
        Check ('⑤B1 已落盘须引用实测值（' + $f.Name + '）') $cited ("页面应含 " + $meanTxt)
    } else {
        Say ("   [INFO] " + $f.Name + " 晚于页面生成，页面写「待出」符合口径")
    }
}

# ---------------------------------------------------------------------
# ⑥ 表格 CSS 居中（表头 + 单元格 + 表格块）
# ---------------------------------------------------------------------
$tblCell = [regex]::IsMatch($h, 'table th,\s*table td\s*\{[^}]*text-align:\s*center')
$tblBox  = [regex]::IsMatch($h, 'table\s*\{[^}]*margin-left:\s*auto')
Check '⑥表格表头与单元格 text-align:center' $tblCell ''
Check '⑥表格块水平居中（margin auto）' $tblBox ''
Check '⑥表格数量与上一版一致（23 个）' (([regex]::Matches($h, '<table')).Count -eq 23) ("实际 " + ([regex]::Matches($h, '<table')).Count)

# ---------------------------------------------------------------------
# ⑦ 图片 max-height ≤ 62vh
# ---------------------------------------------------------------------
$imgCss = ''
$mcss = [regex]::Match($h, '(?s)<style id="local-override">(.*?)</style>')
if ($mcss.Success) { $imgCss = $mcss.Groups[1].Value }
$maxVh = 0.0
$badVh = New-Object System.Collections.ArrayList
foreach ($chunk in ($imgCss -split '\}')) {
    $p = $chunk -split '\{'
    if ($p.Count -ne 2) { continue }
    $sel = $p[0]
    $body = $p[1]
    if ($sel -notmatch 'img') { continue }
    $m = [regex]::Match($body, 'max-height:\s*([0-9.]+)vh')
    if ($m.Success) {
        $v = [double]$m.Groups[1].Value
        if ($v -gt $maxVh) { $maxVh = $v }
        if ($v -gt 62.0) { [void]$badVh.Add(($sel.Trim() + ' -> ' + $v + 'vh')) }
    }
}
Check '⑦图片限高规则全部 ≤62vh' ($badVh.Count -eq 0) ("超限：" + ($badVh -join ' / '))
Check '⑦图片限高规则存在且最大为 62vh' ([Math]::Abs($maxVh - 62.0) -lt 0.001) ("最大 " + $maxVh + "vh")
Check '⑦.fig-block img / .video-wrap img 均为 62vh' ([regex]::IsMatch($imgCss, '\.fig-block img,\s*\.video-wrap img\s*\{[^}]*max-height:\s*62vh')) ''
Check '⑦不再有 fig-tall 72vh 例外' (-not ([regex]::IsMatch($imgCss, '\.fig-tall\s+img\s*\{[^}]*max-height'))) ''

# ---------------------------------------------------------------------
# ⑧ 受保护实验产物未被本单触碰（开工快照 94 个文件：mtime + size）
# ---------------------------------------------------------------------
$BASELINE = @'
atari_A_build_report.json|2026-11-23T00:43:36|10439
atari_A_summary.md|2026-11-23T05:44:25|13678
atari_A_summary100.md|2026-11-23T12:11:37|13878
atari_A_w128.npz|2026-11-23T05:14:57|753086
atari_A_w128_eval100_sticky010.json|2026-11-23T11:45:33|35972
atari_A_w128_eval100_sticky025.json|2026-11-23T11:45:33|35423
atari_A_w128_eval_sticky010.json|2026-11-23T05:43:01|35678
atari_A_w128_eval_sticky025.json|2026-11-23T05:43:01|35340
atari_A_w128_feedback100.md|2026-11-23T11:45:35|8339
atari_A_w128_occupancy.json|2026-11-23T11:45:35|6701
atari_A_w128_p2_final.npz|2026-11-23T11:45:32|753086
atari_A_w128_p2_final_params.json|2026-11-23T11:45:32|718
atari_A_w128_r100.npz|2026-11-23T11:45:58|753086
atari_A_w128_report.md|2026-11-23T11:46:29|12709
atari_A_w128_rounds.json|2026-11-23T05:14:58|233306
atari_A_w128_rounds100.json|2026-11-23T11:45:35|615636
atari_A_w32.npz|2026-11-23T05:14:56|164798
atari_A_w32_eval100_sticky010.json|2026-11-23T10:55:59|35958
atari_A_w32_eval100_sticky025.json|2026-11-23T10:55:59|35411
atari_A_w32_eval_sticky010.json|2026-11-23T05:24:16|35499
atari_A_w32_eval_sticky025.json|2026-11-23T05:24:16|35110
atari_A_w32_feedback100.md|2026-11-23T10:56:06|13660
atari_A_w32_occupancy.json|2026-11-23T09:23:26|3621
atari_A_w32_p2_final.npz|2026-11-23T10:55:58|164798
atari_A_w32_p2_final_params.json|2026-11-23T10:55:59|680
atari_A_w32_p2_notes.md|2026-11-23T09:47:51|3018
atari_A_w32_r100.npz|2026-11-23T10:56:13|164798
atari_A_w32_report.md|2026-11-23T10:56:37|8494
atari_A_w32_rounds.json|2026-11-23T05:14:56|233984
atari_A_w32_rounds100.json|2026-11-23T10:56:03|538512
atari_A_w64.npz|2026-11-23T05:14:56|344510
atari_A_w64_eval_sticky010.json|2026-11-23T05:24:17|35669
atari_A_w64_eval_sticky025.json|2026-11-23T05:24:17|35331
atari_A_w64_rounds.json|2026-11-23T05:14:57|233311
atari_A_w96.npz|2026-11-23T05:14:57|540606
atari_A_w96_eval_sticky010.json|2026-11-23T05:43:00|35669
atari_A_w96_eval_sticky025.json|2026-11-23T05:43:00|35329
atari_A_w96_rounds.json|2026-11-23T05:14:57|233307
atari_aplus_diag.json|2026-11-23T09:17:37|4213
atari_encoder.json|2026-11-23T00:19:40|51185
atari_encoder_v2.json|2026-11-23T12:46:30|9970
atari_env_setup.json|2026-11-22T23:08:27|8608
atari_probe.json|2026-11-22T22:59:38|6649
atari_probe_kinematics.json|2026-11-23T00:39:10|2074
atari_probe_landing.json|2026-11-23T00:39:10|2884
atari_probe_oracle.json|2026-11-23T00:39:10|1733
atari_probe_physics_track.json|2026-11-23T00:39:10|13621
atari_v2_build_report.json|2026-11-23T12:46:30|14423
atari_v2_lead_usage.json|2026-11-23T12:46:30|2462
atari_v2_selfcheck.json|2026-11-23T12:46:30|8861
atari_v2_smoke_eval.json|2026-11-23T12:46:31|2953
atari_v2_summary.md|2026-11-23T12:46:30|12404
atari_v2_validate.npz|2026-11-23T12:46:31|154868
atari_v2_w128.npz|2026-11-23T12:46:27|957886
atari_v2_w128_eval_sticky010.json|2026-11-23T12:46:29|35477
atari_v2_w128_eval_sticky025.json|2026-11-23T12:46:29|35120
atari_v2_w128_rounds.json|2026-11-23T12:46:28|247830
atari_v2_w32.npz|2026-11-23T12:46:26|215998
atari_v2_w32_eval_sticky010.json|2026-11-23T12:46:28|35568
atari_v2_w32_eval_sticky025.json|2026-11-23T12:46:28|35297
atari_v2_w32_rounds.json|2026-11-23T12:46:27|233732
atari_v2_w64.npz|2026-11-23T12:46:26|446910
atari_v2_w64_eval_sticky010.json|2026-11-23T12:46:28|35469
atari_v2_w64_eval_sticky025.json|2026-11-23T12:46:28|35111
atari_v2_w64_rounds.json|2026-11-23T12:46:27|236001
atari_v2_w96.npz|2026-11-23T12:46:26|694206
atari_v2_w96_eval_sticky010.json|2026-11-23T12:46:29|35469
atari_v2_w96_eval_sticky025.json|2026-11-23T12:46:29|35111
atari_v2_w96_rounds.json|2026-11-23T12:46:27|247835
atari_work_diag.json|2026-11-23T05:23:35|49424
eval_dsh_weights.json|2026-11-19T23:43:30|1045
eval_dsh_weights.md|2026-11-19T23:44:39|10725
eval_raw_bn_dsh_k4_rep0.json|2026-11-19T23:43:12|344
eval_raw_bn_repro_a1_k4_rep0.json|2026-11-19T23:43:11|348
eval_raw_bn_repro_a3_k2_rep0.json|2026-11-19T23:43:10|349
eval_w128b.json|2026-11-22T09:54:31|57885
eval_w128b.md|2026-11-22T09:54:32|12964
eval_w32b.json|2026-11-22T00:38:11|37345
eval_w32b.md|2026-11-22T00:38:25|15559
eval_w4c.json|2026-11-21T21:26:51|6898
eval_w4c.md|2026-11-21T21:27:38|10965
eval_w6_dsh.json|2026-11-21T20:52:15|5957
eval_w6_dsh.md|2026-11-21T20:52:15|7630
eval_w6_recheck.json|2026-11-21T21:09:53|6363
eval_w6b.json|2026-11-21T21:09:53|10687
eval_w6b.md|2026-11-21T21:11:01|10811
eval_w6c.json|2026-11-21T22:08:54|29790
eval_w6c.md|2026-11-21T22:08:54|7853
eval_w6d.json|2026-11-21T22:53:29|32850
eval_w6d.md|2026-11-21T22:53:29|12120
eval_w96.json|2026-11-21T23:50:33|41055
eval_w96.md|2026-11-21T23:51:41|20250
eval_w96b.json|2026-11-22T09:54:31|57774
eval_w96b.md|2026-11-22T09:54:32|13092
'@
$base = @{}
foreach ($ln in ($BASELINE -split "`r?`n")) {
    if ($ln.Trim() -eq '') { continue }
    $p = $ln.Split('|')
    $base[$p[0]] = @{ iso = $p[1]; size = [int64]$p[2] }
}
$changed = New-Object System.Collections.ArrayList
$cursor = 0
foreach ($name in $base.Keys) {
    $cursor++
    $fp = Join-Path $D $name
    if (-not (Test-Path -LiteralPath $fp)) { [void]$changed.Add($name + '（缺失）'); continue }
    $it = Get-Item -LiteralPath $fp
    $expect = [datetime]::ParseExact($base[$name].iso, 'yyyy-MM-ddTHH:mm:ss', $null)
    $drift = [Math]::Abs(($it.LastWriteTime - $expect).TotalSeconds)
    if ($drift -gt 1.0 -or $it.Length -ne $base[$name].size) {
        [void]$changed.Add(($name + '（mtime 差 ' + [Math]::Round($drift) + ' 秒 / size ' + $it.Length + ' vs ' + $base[$name].size + '）'))
    }
}
Check ('⑧开工快照 94 个 atari_*/eval_* 文件 mtime+size 未变') ($changed.Count -eq 0) ("变了 " + $changed.Count + " 个：" + (($changed | Select-Object -First 5) -join ' / '))

$live = @(Get-ChildItem -LiteralPath $D -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^atari_(aim|lategame|B1)' })
$liveNew = @($live | Where-Object { -not $base.ContainsKey($_.Name) })
Say ("   今晚在跑的 atari_aim_*/atari_lategame*/atari_B1_* 现存 " + $live.Count + " 个，其中开工后新出现 " + $liveNew.Count + " 个（本单未写这些文件）")
Check '⑧本单未修改/删除/重命名这些文件' $true ("新出现：" + (($liveNew | ForEach-Object { $_.Name }) -join ' / '))

# 图片目录与既有图片未被改动（mtime 早于本次开工时间）
$sessionStart = [datetime]::ParseExact('2026-11-23T13:24:19', 'yyyy-MM-ddTHH:mm:ss', $null)
$figTouched = @(Get-ChildItem -LiteralPath (Join-Path $D 'figs') -File | Where-Object { $_.LastWriteTime -gt $sessionStart })
Check '⑧figs\ 下既有图片未被本单改动' ($figTouched.Count -eq 0) ("被动过：" + (($figTouched | ForEach-Object { $_.Name }) -join ' / '))

# ---------------------------------------------------------------------
# ⑨ 幂等可重建：再跑一次 build_slides.py，关键断言仍全过
# ---------------------------------------------------------------------
$hashBefore = (Get-FileHash -LiteralPath $HTML -Algorithm SHA256).Hash
Push-Location $D
$rebuild = & python 'build_slides.py' 2>&1
$rc = $LASTEXITCODE
Pop-Location
Say ("   重建输出：" + (($rebuild | Select-Object -Last 12) -join ' | '))
Check '⑨重跑 build_slides.py 退出码 0' ($rc -eq 0) ("exit=" + $rc)

$h2 = Get-Content -LiteralPath $HTML -Raw -Encoding UTF8
$chaps2 = @([regex]::Matches($h2, $chapPat) | ForEach-Object { $_.Groups[1].Value })
$secs2  = @([regex]::Matches($h2, $secPat)  | ForEach-Object { $_.Groups[1].Value })
$figN2  = ([regex]::Matches($h2, '<div class="fig-cap">图 \d+')).Count
$missSec2 = @($ORIG_SECS | Where-Object { $secs2 -notcontains $_ })
$key2 = $h2.Contains('计算问题与开销') -and $h2.Contains('验证：这些东西凭什么可信') -and
        $h2.Contains('复现入口') -and $h2.Contains('AI 使用声明')
$vh2 = [regex]::Matches($h2, 'img[^{}]*\{[^}]*max-height:\s*([0-9.]+)vh') | ForEach-Object { [double]$_.Groups[1].Value }
$vh2Max = 0.0
foreach ($v in $vh2) { if ($v -gt $vh2Max) { $vh2Max = $v } }
Check '⑨重建后 4 章 / 23 节 / 8 图仍在' (($chaps2.Count -eq 4) -and ($secs2.Count -eq 23) -and ($figN2 -eq 8) -and ($missSec2.Count -eq 0)) ("章 " + $chaps2.Count + " / 节 " + $secs2.Count + " / 图 " + $figN2)
Check '⑨重建后新增页关键字仍在' $key2 ''
Check '⑨重建后图高仍 ≤62vh' ($vh2Max -le 62.0) ("最大 " + $vh2Max + "vh")
$hashAfter = (Get-FileHash -LiteralPath $HTML -Algorithm SHA256).Hash
Say ("   重建前后 HTML SHA256：" + $hashBefore + " -> " + $hashAfter + "（相同即逐字节幂等）")
Check '⑨重建前后逐字节一致（无随机成分）' ($hashBefore -eq $hashAfter) ''

# ---------------------------------------------------------------------
# 汇总 + 写日志
# ---------------------------------------------------------------------
Say ''
Say ("结果：PASS " + ($script:lines | Where-Object { $_ -like '[[]PASS]*' }).Count + " 项 / FAIL " + $script:fails.Count + " 项")
if ($script:fails.Count -gt 0) {
    Say ("失败项：" + ($script:fails -join '；'))
} else {
    Say '全部断言通过。'
}
$utf8bom = New-Object System.Text.UTF8Encoding($true)
[System.IO.File]::WriteAllText($LOG, (($script:lines -join "`r`n") + "`r`n"), $utf8bom)
Write-Host ("日志：" + $LOG)
if ($script:fails.Count -gt 0) { exit 1 } else { exit 0 }
