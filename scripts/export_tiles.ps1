# 把 1000 个瓦片打成 zip，用于 GitHub Release 或网盘分发。
# 不要把这个 zip 提交进 git 历史。
#
# 用法:
#   pwsh scripts/export_tiles.ps1                      # 输出到仓库上一级的 dataset_v2_tiles.zip
#   pwsh scripts/export_tiles.ps1 -Out D:\share\tiles.zip
param(
    [string]$Out = ''
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$tiles = Join-Path $root 'problem1/dataset_v2/tiles'

if (-not (Test-Path $tiles)) { throw "找不到瓦片目录: $tiles" }
$n = (Get-ChildItem $tiles -Filter *.npz | Measure-Object).Count
$mb = [math]::Round(((Get-ChildItem $tiles -File | Measure-Object Length -Sum).Sum / 1MB), 1)
Write-Host "瓦片: $n 个, $mb MB"

if ([string]::IsNullOrWhiteSpace($Out)) {
    $Out = Join-Path (Split-Path -Parent $root) 'dataset_v2_tiles.zip'
}
if (Test-Path $Out) { Remove-Item $Out -Force }

Write-Host "打包到: $Out"
Compress-Archive -Path (Join-Path $tiles '*') -DestinationPath $Out -CompressionLevel Optimal
$zipMb = [math]::Round((Get-Item $Out).Length / 1MB, 1)
Write-Host "完成: $zipMb MB" -ForegroundColor Green
Write-Host "下一步: 在 GitHub 建 Release 上传该 zip，或放团队网盘；README §8 有说明。" -ForegroundColor Green
