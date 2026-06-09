param([string]$Name = "edge_agent")

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$script = Join-Path $root "scripts\\release_package.ps1"
if (-not (Test-Path $script)) {
  Write-Host "[release] scripts/release_package.ps1 not found: $script" -ForegroundColor Red
  exit 1
}
& $script @PSBoundParameters
