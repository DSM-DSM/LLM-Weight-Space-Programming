# 03-acceptance.ps1 -- 逐条执行工单的 9 条 ACCEPTANCE COMMANDS，记录命令原文 + 退出码
# 实现说明：每条验收命令写入独立的临时 .ps1（UTF-8 带 BOM，供 PowerShell 5.1 正确解析中文路径），
#           再用 powershell.exe -File 跑，从而拿到真实退出码（避免 scriptblock 里 exit 直接终止本脚本）。
$ErrorActionPreference = 'Continue'
$BASE = 'D:\博士课程\数据科学中的计算机技能Ⅰ\环境配置'
$LOG  = Join-Path (Join-Path $BASE 'logs') 'acceptance-selfcheck.log'
$enc  = New-Object System.Text.UTF8Encoding($false)
$encBom = New-Object System.Text.UTF8Encoding($true)
[System.IO.File]::WriteAllText($LOG, "", $enc)
function W([string]$s) { [System.IO.File]::AppendAllText($LOG, $s + "`r`n", $enc) }

$checks = @(
  @{ n = 1; cmd = @'
$py='D:\Anaconda\envs\llm-surgery\python.exe'; if(-not(Test-Path $py)){exit 1}; $v=(& $py -c "import sys;print(sys.version_info.major*100+sys.version_info.minor)").Trim(); if([int]$v -lt 312){exit 1}; exit 0
'@ },
  @{ n = 2; cmd = @'
$o=(& 'D:\Anaconda\Scripts\conda.exe' env list 2>&1 | Out-String); if($o -match 'llm-surgery' -and $o -match 'envs.llm-surgery'){exit 0}else{exit 1}
'@ },
  @{ n = 3; cmd = @'
$py='D:\Anaconda\envs\llm-surgery\python.exe'; $r=(& $py -c "import torch;print(torch.cuda.is_available(), torch.version.cuda, torch.__version__)" 2>&1 | Out-String).Trim(); if($r -notmatch 'True'){exit 1}; if($r -notmatch 'cu[0-9]'){exit 1}; exit 0
'@ },
  @{ n = 4; cmd = @'
$py='D:\Anaconda\envs\llm-surgery\python.exe'; & $py -c "import torch,torchvision,numpy,PIL,matplotlib,pypdf;d=torch.device('cuda');m=torch.nn.Conv2d(3,8,3).to(d);x=torch.randn(2,3,32,32,device=d);y=m(x).mean();y.backward();assert m.weight.grad is not None;print('smoke_ok',torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0))"; if($LASTEXITCODE -ne 0){exit 1}; exit 0
'@ },
  @{ n = 5; cmd = @'
$py='D:\Anaconda\envs\llm-surgery\python.exe'; $r=(& $py -m pytest 'D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\tests' -q 2>&1 | Out-String); if($r -notmatch '54 passed'){exit 1}; exit 0
'@ },
  @{ n = 6; cmd = @'
$py='D:\Anaconda\envs\llm-surgery\python.exe'; & $py -m pip check | Out-Null; if($LASTEXITCODE -ne 0){exit 1}; exit 0
'@ },
  @{ n = 7; cmd = @'
$p='D:\博士课程\数据科学中的计算机技能Ⅰ\环境配置\llm-surgery-环境说明.md'; if(-not(Test-Path $p)){exit 1}; if((Get-Item $p).Length -lt 1500){exit 1}; foreach($k in @('Python','torch','CUDA','conda activate llm-surgery','pip freeze')){ if(-not(Select-String -Path $p -Pattern ([regex]::Escape($k)) -Quiet)){exit 1} }; exit 0
'@ },
  @{ n = 8; cmd = @'
$p='D:\博士课程\数据科学中的计算机技能Ⅰ\环境配置\llm-surgery-pip-freeze.txt'; if(-not(Test-Path $p)){exit 1}; if(-not(Select-String -Path $p -Pattern '^torch==' -Quiet)){exit 1}; if(((Get-Content $p | Where-Object {$_ -match '=='}).Count) -lt 10){exit 1}; exit 0
'@ },
  @{ n = 9; cmd = @'
$root='D:\博士课程\数据科学中的计算机技能Ⅰ'; $exp=@(' M .gitignore',' M homework/homework-02/starter-code/image-convolution.R',' M homework/homework-02/starter-code/image-convolution.cpp',' M homework/homework-02/starter-code/kalman-filtering.cpp') | Sort-Object; $act=(& git -C $root status --porcelain | Where-Object { $_ -notmatch '^\?\?' } | ForEach-Object { $_.TrimEnd() }) | Sort-Object; if(Compare-Object $exp $act){exit 1}; $fp=(& git -C (Join-Path $root 'final-project') status --porcelain | Where-Object { $_ -notmatch '^\?\?' }); if($fp){exit 1}; exit 0
'@ }
)

W ('=== acceptance self-check started_at: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz') + ' ===')
W 'note: 每条命令写入临时 .ps1 后用 powershell.exe -File 执行，退出码为该脚本真实退出码'
$fail = 0
foreach ($c in $checks) {
    $tmp = Join-Path $env:TEMP ('dsh-acc-check-' + $c.n + '.ps1')
    [System.IO.File]::WriteAllText($tmp, $c.cmd, $encBom)
    W ''
    W ('===== ACCEPTANCE CHECK ' + $c.n + ' =====')
    W ('$ powershell.exe -NoProfile -ExecutionPolicy Bypass -File ' + $tmp)
    W '--- command body ---'
    W $c.cmd.Trim()
    W '--- raw output ---'
    $out = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $tmp 2>&1 | Out-String
    $code = $LASTEXITCODE
    W $out
    if ($code -eq 0) { W ('RESULT: PASS (exit ' + $code + ')') } else { $fail++; W ('RESULT: FAIL (exit ' + $code + ')') }
}

W ''
W '===== SUMMARY ====='
W ('FAILED_COUNT=' + $fail)
W ('finished_at: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'))
exit $fail
