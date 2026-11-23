# 本机 V1 最小版验收记录（本工单 939e8185）
# 逐条执行工单 ACCEPTANCE COMMANDS 原文，再对本机产物目录做同口径检查。
# 用法：powershell -NoProfile -File code\acceptance_local.ps1
$ErrorActionPreference = 'Stop'
$root = 'D:\博士课程\数据科学中的计算机技能Ⅰ'
$v1 = Join-Path $root '新方向\v1_video'
$lm = Join-Path $v1 'local_min'
$log = Join-Path $lm 'acceptance.log'
$lines = New-Object System.Collections.Generic.List[string]
function Add-Line([string]$text) { $lines.Add($text); Write-Output $text }
function Add-Result([string]$name, [string]$command, [int]$code, [string]$note) {
  Add-Line "[$name] exit_code=$code"
  Add-Line "命令：$command"
  Add-Line "结果：$note"
  Add-Line ""
}

Add-Line "V1 本机最小版验收记录"
Add-Line ("时间：" + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
Add-Line "交付根：$v1（根目录=上一张工单远端跑；local_min=本工单本机跑）"
Add-Line ""

# ---- 1..5 工单原文（路径必须是工单给的绝对路径） ----
$cmd1 = @'
$p='D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\v1_results.csv'; if(-not(Test-Path $p)){exit 1}; if((Get-Content $p).Count -lt 6){exit 1}; foreach($k in @('defect','arm','mse_before','mse_after','ssim_before','ssim_after')){ if(-not(Select-String -Path $p -Pattern $k -Quiet)){exit 1} }; foreach($a in @('V0','V1_llm','V2_random','V3_oracle')){ if(-not(Select-String -Path $p -Pattern $a -Quiet)){exit 1} }; exit 0
'@
& powershell -NoProfile -Command $cmd1
Add-Result 'acceptance 1' $cmd1.Trim() $LASTEXITCODE ("行数={0}；列名与四种臂齐全" -f (Get-Content (Join-Path $v1 'v1_results.csv')).Count)

$cmd2 = @'
$d='D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\demo'; if(-not(Test-Path $d)){exit 1}; $g=Get-ChildItem $d -Filter *.gif; if($g.Count -lt 2){exit 1}; exit 0
'@
& powershell -NoProfile -Command $cmd2
Add-Result 'acceptance 2' $cmd2.Trim() $LASTEXITCODE ("GIF 数={0}" -f (Get-ChildItem (Join-Path $v1 'demo') -Filter *.gif).Count)

$cmd3 = @'
$l='D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\run_v1.log'; if(-not(Test-Path $l)){exit 1}; if((Get-Item $l).Length -lt 5000){exit 1}; if(-not(Select-String -Path $l -Pattern 'V1_OK' -Quiet)){exit 1}; exit 0
'@
& powershell -NoProfile -Command $cmd3
Add-Result 'acceptance 3' $cmd3.Trim() $LASTEXITCODE ("字节={0}；末行={1}" -f (Get-Item (Join-Path $v1 'run_v1.log')).Length, (Get-Content (Join-Path $v1 'run_v1.log') -Tail 1))

$cmd4 = @'
$p='D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\llm_diagnoses.jsonl'; if(-not(Test-Path $p)){exit 1}; if((Get-Content $p).Count -lt 2){exit 1}; if(-not(Select-String -Path $p -Pattern 'defect_type' -Quiet)){exit 1}; exit 0
'@
& powershell -NoProfile -Command $cmd4
Add-Result 'acceptance 4' $cmd4.Trim() $LASTEXITCODE ("行数={0}" -f (Get-Content (Join-Path $v1 'llm_diagnoses.jsonl')).Count)

$cmd5 = @'
$m='D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\v1_report.md'; if(-not(Test-Path $m)){exit 1}; if((Get-Item $m).Length -lt 1000){exit 1}; foreach($k in @('诊断','修复','结论')){ if(-not(Select-String -Path $m -Pattern ([regex]::Escape($k)) -Quiet)){exit 1} }; exit 0
'@
& powershell -NoProfile -Command $cmd5
Add-Result 'acceptance 5' $cmd5.Trim() $LASTEXITCODE ("字节={0}" -f (Get-Item (Join-Path $v1 'v1_report.md')).Length)

$cmd6 = @'
$root='D:\博士课程\数据科学中的计算机技能Ⅰ'; $exp=@(' M .gitignore',' M homework/homework-02/starter-code/image-convolution.R',' M homework/homework-02/starter-code/image-convolution.cpp',' M homework/homework-02/starter-code/kalman-filtering.cpp') | Sort-Object; $act=(& git -C $root status --porcelain | Where-Object { $_ -notmatch '^\?\?' } | ForEach-Object { $_.TrimEnd() }) | Sort-Object; if(Compare-Object $exp $act){exit 1}; $fp=(& git -C (Join-Path $root 'final-project') status --porcelain | Where-Object { $_ -notmatch '^\?\?' }); if($fp.Count -gt 2){exit 1}; exit 0
'@
& powershell -NoProfile -Command $cmd6
Add-Result 'acceptance 6' $cmd6.Trim() $LASTEXITCODE ("final-project 非 ?? 改动={0}（上限 2）" -f (& git -C (Join-Path $root 'final-project') status --porcelain | Where-Object { $_ -notmatch '^\?\?' }).Count)

Add-Line "说明：acceptance 1-5 命中的是 v1_video 根目录（上一张工单的远端产物，本机 17:16 同步）；"
Add-Line "      本工单自己的本机产物在 v1_video\local_min\，下面用同一口径再检一遍（这一组才是本工单的执行证据）。"
Add-Line ""

# ---- 本机产物同口径检查（把上面的路径换成 local_min） ----
$localChecks = @(
  @{ name = 'local 1'; path = (Join-Path $lm 'v1_results.csv'); kind = 'csv' },
  @{ name = 'local 2'; path = (Join-Path $lm 'demo'); kind = 'dir' },
  @{ name = 'local 3'; path = (Join-Path $lm 'run_v1.log'); kind = 'log' },
  @{ name = 'local 4'; path = (Join-Path $lm 'llm_diagnoses.jsonl'); kind = 'jsonl' },
  @{ name = 'local 5'; path = (Join-Path $lm 'v1_report.md'); kind = 'report' }
)
foreach ($c in $localChecks) {
  $code = 1; $note = ''
  switch ($c.kind) {
    'csv' {
      if (Test-Path $c.path) {
        $rows = Get-Content $c.path
        $keysOk = $true
        foreach ($k in @('defect', 'arm', 'mse_before', 'mse_after', 'ssim_before', 'ssim_after')) {
          if (-not (Select-String -Path $c.path -Pattern $k -Quiet)) { $keysOk = $false }
        }
        $armsOk = $true
        foreach ($a in @('V0', 'V1_llm', 'V2_random', 'V3_oracle')) {
          if (-not (Select-String -Path $c.path -Pattern $a -Quiet)) { $armsOk = $false }
        }
        if ($rows.Count -ge 6 -and $keysOk -and $armsOk) { $code = 0 }
        $note = "行数={0}；列名齐={1}；四臂齐={2}" -f $rows.Count, $keysOk, $armsOk
      }
    }
    'dir' {
      if (Test-Path $c.path) {
        $g = Get-ChildItem $c.path -Filter *.gif
        if ($g.Count -ge 2) { $code = 0 }
        $note = "GIF 数={0}（{1}）" -f $g.Count, (($g | ForEach-Object { $_.Name }) -join ',')
      }
    }
    'log' {
      if (Test-Path $c.path) {
        $len = (Get-Item $c.path).Length
        $hasOk = Select-String -Path $c.path -Pattern 'V1_OK' -Quiet
        if ($len -ge 5000 -and $hasOk) { $code = 0 }
        $note = "字节={0}；含 V1_OK={1}；末行={2}" -f $len, $hasOk, (Get-Content $c.path -Tail 1)
      }
    }
    'jsonl' {
      if (Test-Path $c.path) {
        $rows = Get-Content $c.path
        $hasKey = Select-String -Path $c.path -Pattern 'defect_type' -Quiet
        if ($rows.Count -ge 2 -and $hasKey) { $code = 0 }
        $note = "行数={0}；含 defect_type={1}" -f $rows.Count, $hasKey
      }
    }
    'report' {
      if (Test-Path $c.path) {
        $len = (Get-Item $c.path).Length
        $wordsOk = $true
        foreach ($k in @('诊断', '修复', '结论')) {
          if (-not (Select-String -Path $c.path -Pattern ([regex]::Escape($k)) -Quiet)) { $wordsOk = $false }
        }
        if ($len -ge 1000 -and $wordsOk) { $code = 0 }
        $note = "字节={0}；含诊断/修复/结论={1}" -f $len, $wordsOk
      }
    }
  }
  Add-Result $c.name $c.path $code $note
}

# ---- 独立指标复核：自写 numpy SSIM 复算 + state 结构核对 ----
& 'D:\Anaconda\envs\llm-surgery\python.exe' (Join-Path $lm 'code\independent_check.py') 2>&1 | Out-Null
$indCode = $LASTEXITCODE
$indTail = (Get-Content (Join-Path $lm 'independent_metric_check.log') -Tail 1)
$indWorst = (Select-String -Path (Join-Path $lm 'independent_metric_check.log') -Pattern 'worst_relative' | Select-Object -First 1).Line
Add-Result 'independent check' 'python code\independent_check.py' $indCode ("{0}；{1}" -f $indTail, $indWorst)

# ---- 原件未被改写：远端跑那批文件的 MD5 清单仍应全部匹配 ----
Push-Location $root
& 'D:\Anaconda\envs\llm-surgery\python.exe' (Join-Path $v1 'code\md5_manifest.py') --root $v1 --verify 2>&1 | ForEach-Object { Add-Line $_ }
$md5Code = $LASTEXITCODE
Pop-Location
Add-Line "（上面若失败，说明根目录里上一张工单产物的某个文件被改过了；本工单没有写这些文件。）"
Add-Line ""

# ---- 本机产物自己的 MD5 清单 ----
& 'D:\Anaconda\envs\llm-surgery\python.exe' (Join-Path $lm 'code\md5_manifest.py') --root $lm 2>&1 | ForEach-Object { Add-Line $_ }
& 'D:\Anaconda\envs\llm-surgery\python.exe' (Join-Path $lm 'code\md5_manifest.py') --root $lm --verify 2>&1 | ForEach-Object { Add-Line $_ }
$localMd5Code = $LASTEXITCODE
Add-Line ""

# ---- 密钥零泄漏扫描：任何产物里都不应出现 sk- 形状的字符串 ----
$leaks = Get-ChildItem $lm -Recurse -File | Where-Object { $_.Extension -in '.md', '.csv', '.json', '.jsonl', '.log', '.txt', '.py', '.ps1' } |
  Select-String -Pattern 'sk-[A-Za-z0-9]{16,}'
Add-Result 'secret scan' 'Get-ChildItem local_min -Recurse | Select-String sk-[A-Za-z0-9]{16,}' ([int]($leaks.Count -gt 0)) ("命中={0}（0 期望）" -f $leaks.Count)

Add-Line ("md5(远端原件核验) exit={0}；md5(本机产物核验) exit={1}" -f $md5Code, $localMd5Code)
$lines | Set-Content -Path $log -Encoding utf8
Write-Output ("ACCEPTANCE_LOG_WRITTEN {0}" -f $log)
