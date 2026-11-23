# -*- coding: utf-8 -*-
# _w64b_accept.ps1：把交付件同步到会话工作目录，并在那里**原样**跑本单的两条验收命令
$src = "D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen"
$dst = "D:\AI-Company\AI-Company-s7_weightgen"
$files = @(
  "w64b_dsh.npz", "w64b_forward_log.md", "w64b_rounds.json", "w64b_bilinear.json",
  "w64b_forward_budget.json", "w64b_build.py", "w64b_bilinear_check.py", "w64b_forward.py",
  "w64b_build_report.json", "w64b_verify.py"
)
foreach ($f in $files) {
  if (Test-Path (Join-Path $src $f)) { Copy-Item (Join-Path $src $f) (Join-Path $dst $f) -Force }
  else { Write-Host "缺件: $f" }
}
Set-Location $dst
Write-Host ("cwd = " + (Get-Location))
Write-Host "文件清单："
Get-ChildItem w64b_* | Select-Object Name, Length | Format-Table -AutoSize

Write-Host "=== 验收命令 1 ==="
if ((Test-Path 'w64b_forward_log.md') -and (Test-Path 'w64b_dsh.npz')) { $e1 = 0 } else { $e1 = 1 }
Write-Host ("exit code = " + $e1)

Write-Host "=== 验收命令 2 ==="
$l = Get-Content 'w64b_forward_log.md' -Raw
$cnt = ([regex]::Matches($l,'ROUND')).Count
if ($cnt -ge 50) { $e2 = 0 } else { $e2 = 1 }
Write-Host ("ROUND 出现次数 = " + $cnt + "；exit code = " + $e2)

Write-Host ("=== 合计：命令1 exit=" + $e1 + "，命令2 exit=" + $e2)
