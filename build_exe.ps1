param(
  [string]$Name = "edge_agent",
  [switch]$Console,
  [switch]$OneFile,
  [switch]$IncludeModels,
  [switch]$IncludeTorch
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$script = Join-Path $root "scripts\\build_exe.ps1"
if (-not (Test-Path $script)) {
  Write-Host "[build] scripts/build_exe.ps1 not found: $script" -ForegroundColor Red
  exit 1
}
& $script @PSBoundParameters
