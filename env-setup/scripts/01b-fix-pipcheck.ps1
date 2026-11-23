# 01b-fix-pipcheck.ps1 -- 补充步骤：解决用户级 site-packages 渗入导致的 pip check 冲突
#   C:\Users\YJY\AppData\Roaming\Python\Python313\site-packages 里有历史遗留的 azure-core / azure-identity /
#   msal / msal-extensions（不属于本工单范围、也不能改动），它们对 requests / cryptography / pyjwt 有声明依赖，
#   因此新环境里 pip check 会报冲突。解决办法是在本环境内安装这三个纯第三方依赖，绝不动用户级目录与 base 环境。
# ASCII only on purpose (Windows PowerShell 5.1 mis-parses BOM-less UTF-8 scripts).
$PY   = 'D:\Anaconda\envs\llm-surgery\python.exe'
$LOG  = 'D:\博士课程\数据科学中的计算机技能Ⅰ\环境配置\logs\pip-install.log'
$enc  = New-Object System.Text.UTF8Encoding($false)
$env:PIP_PROGRESS_BAR = 'off'
function W([string]$s) { [System.IO.File]::AppendAllText($LOG, $s + "`r`n", $enc) }
function Run([string]$title, [string[]]$argv) {
    W ""
    W ('===== ' + $title + ' =====')
    W ('started_at: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
    W ('$ ' + ($argv -join ' '))
    $out = & $argv[0] $argv[1..($argv.Length-1)] 2>&1 | Out-String
    $code = $LASTEXITCODE
    W $out
    W ('--- EXIT CODE: ' + $code + ' ---')
    W ('finished_at: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
    return $code
}

W ""
W "################ SUPPLEMENT (recorded after the main run) ################"
W "NOTE-1: the last section of the main run ('import torch version report') failed only because of a"
W "        PowerShell nested-double-quote quoting bug in that one-liner (the outer quotes were swallowed)."
W "        It is NOT an environment problem; the corrected run is below and in verify-smoke.log."
W "NOTE-2: 'pip check' reported conflicts coming from user-level site-packages"
W "        C:\Users\YJY\AppData\Roaming\Python\Python313\site-packages (azure-core 1.41.0 / azure-identity 1.25.3 /"
W "        msal 1.37.0 / msal-extensions 1.3.1, pre-existing, out of scope, NOT modified)."
W "        Fix that stays inside scope: install their declared deps into THIS env only."

Run 'pip install requests cryptography pyjwt (to satisfy leaked user-site azure/msal deps)' `
    @($PY,'-m','pip','install','requests','cryptography','pyjwt')

Run 'pip check (after supplement)' @($PY,'-m','pip','check')

W ""
W '===== import torch version report (corrected quoting) ====='
W ('$ ' + $PY + ' -c "import sys,torch;print(...)"')
$script = 'import sys,torch;print("python",sys.version.split()[0]);print("torch",torch.__version__);print("torch.version.cuda",torch.version.cuda);print("torch.cuda.is_available",torch.cuda.is_available());print("device",torch.cuda.get_device_name(0));print("capability",torch.cuda.get_device_capability(0))'
$out = & $PY -c $script 2>&1 | Out-String
W $out
W ('--- EXIT CODE: ' + $LASTEXITCODE + ' ---')
W ('SUPPLEMENT_DONE ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
exit 0
