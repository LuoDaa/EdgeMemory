$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$script = Join-Path $root "scripts\\start_llama_and_server.ps1"
if (-not (Test-Path $script)) {
  Write-Host "[start] scripts/start_llama_and_server.ps1 not found: $script" -ForegroundColor Red
  exit 1
}
& $script
