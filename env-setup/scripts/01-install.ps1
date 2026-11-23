# 01-install.ps1 -- install pip upgrade + CUDA torch/torchvision + remaining third-party deps
# ASCII only on purpose (Windows PowerShell 5.1 mis-parses BOM-less UTF-8 scripts).
$ErrorActionPreference = 'Continue'
$PY   = 'D:\Anaconda\envs\llm-surgery\python.exe'
$LOGD = 'D:\博士课程\数据科学中的计算机技能Ⅰ\环境配置\logs'
$LOG  = Join-Path $LOGD 'pip-install.log'
$enc  = New-Object System.Text.UTF8Encoding($false)
$env:PIP_PROGRESS_BAR = 'off'   # logging only: keep raw log readable, no behavioural change
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'

function W([string]$s) { [System.IO.File]::AppendAllText($LOG, $s + "`r`n", $enc) }

function Run([string]$title, [string[]]$argv) {
    W ""
    W ('===== ' + $title + ' =====')
    W ('started_at: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
    W ('$ ' + $argv -join ' ')
    $out = & $argv[0] $argv[1..($argv.Length-1)] 2>&1 | Out-String
    $code = $LASTEXITCODE
    W $out
    W ('--- EXIT CODE: ' + $code + ' ---')
    W ('finished_at: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
    W ""
    return $code
}

[System.IO.File]::WriteAllText($LOG, "", $enc)
W "=== pip install session for conda env llm-surgery ==="
W ("started_at: " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'))
W "python: $PY"
W ""
W "environment variable used for readability of this log only: PIP_PROGRESS_BAR=off"

Run 'pip --version' @($PY,'-m','pip','--version')
Run 'pip config list' @($PY,'-m','pip','config','list')

Run 'pip install -U pip' @($PY,'-m','pip','install','-U','pip')

$rc1 = Run 'pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130' `
    @($PY,'-m','pip','install','torch','torchvision','--index-url','https://download.pytorch.org/whl/cu130')
if ($rc1 -ne 0) {
    W "cu130 install failed: now falling back to cu128 (ticket order: cu130 -> cu128 -> default PyPI)."
    $rc1 = Run 'pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128' `
        @($PY,'-m','pip','install','torch','torchvision','--index-url','https://download.pytorch.org/whl/cu128')
    if ($rc1 -ne 0) {
        W "cu128 install failed as well. STOP: default PyPI would give CPU wheels (unacceptable downgrade)."
        W "ABORTING - nothing else installed."
        exit 2
    }
}

Run 'pip install numpy pillow matplotlib pypdf pytest ipykernel' `
    @($PY,'-m','pip','install','numpy','pillow','matplotlib','pypdf','pytest','ipykernel')

$rc3 = Run 'pip install lpips (optional)' @($PY,'-m','pip','install','lpips')
if ($rc3 -ne 0) { W 'lpips: OPTIONAL - not installed (see log above).' }

Run 'pip check' @($PY,'-m','pip','check')
Run 'import torch version report' @($PY,'-c','import torch,sys;print("python",sys.version.split()[0]);print("torch",torch.__version__);print("torch.version.cuda",torch.version.cuda);print("torch.cuda.is_available",torch.cuda.is_available())')

W ('ALL_DONE ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
exit 0
