# 02-verify.ps1 -- acceptance smoke tests 5a/5a-bis/5b/5c/5d, raw command + raw output into verify-smoke.log
# ASCII only on purpose (Windows PowerShell 5.1 mis-parses BOM-less UTF-8 scripts).
$ErrorActionPreference = 'Continue'
$PY     = 'D:\Anaconda\envs\llm-surgery\python.exe'
$BASE   = 'D:\博士课程\数据科学中的计算机技能Ⅰ\环境配置'
$LOG    = Join-Path (Join-Path $BASE 'logs') 'verify-smoke.log'
$FREEZE = Join-Path $BASE 'llm-surgery-pip-freeze.txt'
$TESTS  = 'D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\tests'
$PROBE  = Join-Path (Join-Path $BASE 'scripts') 'probe_env.py'
$enc    = New-Object System.Text.UTF8Encoding($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PIP_PROGRESS_BAR = 'off'

[System.IO.File]::WriteAllText($LOG, "", $enc)
function W([string]$s) { [System.IO.File]::AppendAllText($LOG, $s + "`r`n", $enc) }

function Run([string]$title, [string[]]$argv) {
    W ""
    W ('===== ' + $title + ' =====')
    W ('started_at: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
    W ('$ ' + ($argv -join ' '))
    W '--- raw output (stdout+stderr) ---'
    $out = & $argv[0] $argv[1..($argv.Length-1)] 2>&1 | Out-String
    $code = $LASTEXITCODE
    W $out
    W ('--- EXIT CODE: ' + $code + ' ---')
    W ('finished_at: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
    return $code
}

W "=== VERIFY for conda env llm-surgery: 每条命令原文 + 原始输出 ==="
W ("started_at : " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'))
W "interpreter: $PY"
W "host       : $env:COMPUTERNAME"
W "ps_version : $($PSVersionTable.PSVersion)"
W ("pwsh       : " + [bool](Get-Command pwsh -ErrorAction SilentlyContinue) + " (expected False: Windows PowerShell 5.1 only)")

W ""
W "##### 5a + 5b : import smoke and real GPU forward/backward (script: scripts\probe_env.py) #####"
$rcProbe = Run '5a/5b probe_env.py' @($PY,$PROBE)

W ""
W "##### 5c : project-level pytest on final-project\tests #####"
W ("tests path : " + $TESTS)
$rcPytest = Run '5c pytest' @($PY,'-m','pytest',$TESTS,'-q')

W ""
W "##### 5d-1 : pip check #####"
$rcCheck = Run '5d-1 pip check' @($PY,'-m','pip','check')

W ""
W "##### 5d-2 : pip freeze (full, also written to llm-surgery-pip-freeze.txt) #####"
W ('$ ' + $PY + ' -m pip freeze')
$freezeOut = & $PY -m pip freeze 2>&1 | Out-String
$rcFreeze = $LASTEXITCODE
W '--- raw output ---'
W $freezeOut
W ('--- EXIT CODE: ' + $rcFreeze + ' ---')
[System.IO.File]::WriteAllText($FREEZE, $freezeOut, $enc)

W ""
W "##### 5e : env disk usage #####"
$size = (Get-ChildItem 'D:\Anaconda\envs\llm-surgery' -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum)
W ('$ Get-ChildItem D:\Anaconda\envs\llm-surgery -Recurse -File | Measure-Object Length -Sum')
W ('files=' + $size.Count + '  bytes=' + $size.Sum + '  GB=' + [math]::Round($size.Sum/1GB,2))
W ('$ D: free GB = ' + [math]::Round((Get-PSDrive D).Free/1GB,2))

W ""
W "##### 5f : nvidia-smi at verification time #####"
W (& nvidia-smi 2>&1 | Out-String)

W ""
W "##### 5g : conda list -n llm-surgery (conda-managed view) #####"
W (& 'D:\Anaconda\Scripts\conda.exe' list -n llm-surgery 2>&1 | Out-String)

W ""
W "##### SUMMARY #####"
W ('5a/5b probe exit      : ' + $rcProbe)
W ('5c pytest exit        : ' + $rcPytest)
W ('5d pip check exit     : ' + $rcCheck)
W ('5d pip freeze exit    : ' + $rcFreeze)
W ('ALL_DONE ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
exit 0
