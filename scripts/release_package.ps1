param([string]$Name = "edge_agent")

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not (Test-Path (Join-Path $root "edge_agent.yaml"))) {
  $root = Split-Path -Parent $root
}
$src = Join-Path $root "dist\$Name"
$out = Join-Path $root "release\$Name"

if (-not (Test-Path $src)) {
  Write-Host "[release] dist folder not found: $src" -ForegroundColor Red
  exit 1
}

Remove-Item $out -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $out | Out-Null

Copy-Item "$src\*" $out -Recurse -Force

Remove-Item "$out\**\__pycache__" -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item "$out\edge_agent*.log" -Force -ErrorAction SilentlyContinue

New-Item -ItemType Directory -Force -Path "$out\data","$out\logs","$out\loras" | Out-Null

Write-Host "[release] done: $out" -ForegroundColor Green
