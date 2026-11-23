# -*- coding: utf-8 -*-
# _w64b_finish.ps1：等主跑（50 轮前向）落完，再依次做收尾（不跑前向、不耗预算）
$ErrorActionPreference = "Continue"
Set-Location "D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen"
$deadline = (Get-Date).AddMinutes(60)
while ((Get-Date) -lt $deadline) {
    $n = 0
    if (Test-Path w64b_forward_budget.json) {
        try { $n = (Get-Content w64b_forward_budget.json -Raw | ConvertFrom-Json).used.Count } catch { $n = 0 }
    }
    if (($n -ge 50) -and (Test-Path w64b_round_data\w64b_round49_record.json)) { break }
    Start-Sleep -Seconds 5
}
Write-Host ("=== ledger count = " + $n + " @ " + (Get-Date -Format "HH:mm:ss"))
Start-Sleep -Seconds 5

Write-Host "=== 1) 重建日志 + rounds.json + 交付 npz + 结论段"
python w64b_forward.py --rebuild-log
Write-Host "exit=$LASTEXITCODE"

Write-Host "=== 2) 双线性核验（h2 → 落点列 R²）"
python w64b_bilinear_check.py
Write-Host "exit=$LASTEXITCODE"

Write-Host "=== 3) 构造侧自检（逐位重建 w6d + 50 轮计划表）"
python w64b_build.py --report
Write-Host "exit=$LASTEXITCODE"

Write-Host "=== 4) 交付自检"
python w64b_verify.py
Write-Host "exit=$LASTEXITCODE"
