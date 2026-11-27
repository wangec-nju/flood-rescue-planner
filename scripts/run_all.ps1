# 按顺序复现已完成的全部结果。
# 用法: pwsh scripts/run_all.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Step($label, $cmd) {
    Write-Host "`n=== $label ===" -ForegroundColor Cyan
    Write-Host $cmd -ForegroundColor DarkGray
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Invoke-Expression $cmd
    Write-Host ("    done in {0:N1}s" -f $sw.Elapsed.TotalSeconds) -ForegroundColor DarkGray
}

Step '20 项数据校验（应输出 20/20）'      'python problem1/validate_dataset_v2.py'
Step '第三方审计（failures 应全为 0）'    'python problem1/acceptance_review_v2.py'
Step 'ENL 实测 + 双锚点归一化诊断'        'python problem1/radiometry.py'
Step '阶段1 纯 SAR 阈值（IoU≈0.395）'     'python problem1/baseline_threshold.py'
Step '阶段2 灾前水体分类器（IoU≈0.587）'  'python problem1/water_classifier.py'
Step '阶段3 随机森林（IoU≈0.685，约4分钟）' 'python problem1/rf_model.py'
Step '五折空间划分（跨折共享边应为 0）'    'python problem1/cv5.py'

Write-Host "`n全部完成。结果在 problem1/results/ 下，逐目录看 README.md。" -ForegroundColor Green
Write-Host "对照 README.md §4 的预期数字确认环境正常。" -ForegroundColor Green
