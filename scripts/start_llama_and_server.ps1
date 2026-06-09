# 启动 llama-server（后台最小化）+ uvicorn，一条命令搞定

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
chcp 65001 > $null
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not (Test-Path (Join-Path $root "edge_agent.yaml"))) {
  $root = Split-Path -Parent $root
}

# 端侧稳态默认值（避免用户手动调参数）
if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_ALLOW_EXTERNAL_LLM_RESTART)) { $env:EDGE_AGENT_ALLOW_EXTERNAL_LLM_RESTART = "true" }
if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_EMB_MAX_CONCURRENCY)) { $env:EDGE_AGENT_EMB_MAX_CONCURRENCY = "1" }
if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_EMB_QUEUE_TIMEOUT)) { $env:EDGE_AGENT_EMB_QUEUE_TIMEOUT = "30" }
if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_EMB_BG_QUEUE_TIMEOUT)) { $env:EDGE_AGENT_EMB_BG_QUEUE_TIMEOUT = "0.2" }
if ([string]::IsNullOrWhiteSpace($env:LLM_MAX_CONCURRENCY)) { $env:LLM_MAX_CONCURRENCY = "2" }
if ([string]::IsNullOrWhiteSpace($env:LLM_BG_SLOTS)) { $env:LLM_BG_SLOTS = "1" }
if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_RAG_CAND_CACHE_ENABLE)) { $env:EDGE_AGENT_RAG_CAND_CACHE_ENABLE = "true" }
if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_RAG_BUDGET_ENABLE)) { $env:EDGE_AGENT_RAG_BUDGET_ENABLE = "true" }
if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_MERGE_BUDGET_ENABLE)) { $env:EDGE_AGENT_MERGE_BUDGET_ENABLE = "true" }

# Resolve llama-server.exe with flexible layout (supports _internal).
function Find-LlamaExeIn {
  param([string]$DirPath)
  if ([string]::IsNullOrWhiteSpace($DirPath)) { return $null }
  if (-not (Test-Path $DirPath)) { return $null }
  $item = Get-Item -LiteralPath $DirPath -ErrorAction SilentlyContinue
  if ($item -and -not $item.PSIsContainer) {
    if ($item.Name -ieq "llama-server.exe") { return $item.FullName }
    return $null
  }
  $direct = Join-Path $DirPath "llama-server.exe"
  if (Test-Path $direct) { return $direct }
  try {
    $hit = Get-ChildItem -Path $DirPath -Recurse -Filter "llama-server.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($hit) { return $hit.FullName }
  } catch {
    return $null
  }
  return $null
}

function Resolve-LlamaExe {
  param([string]$Root)
  $candidates = @()
  $envDir = $env:LLAMA_SERVER_DIR
  if (-not [string]::IsNullOrWhiteSpace($envDir)) {
    $p = $envDir.Trim()
    if (-not [System.IO.Path]::IsPathRooted($p)) {
      $p = Join-Path $Root $p
    }
    $candidates += $p
  }
  $candidates += @(
    (Join-Path $Root "runtime\\llama-cuda"),
    (Join-Path $Root "_internal\\runtime\\llama-cuda"),
    (Join-Path $Root "llama-server"),
    (Join-Path $Root "_internal\\llama-server"),
    (Join-Path $Root "_internal\\llama-b7342-bin-win-cuda-12.4-x64"),
    (Join-Path $Root "llama-b7342-bin-win-cuda-12.4-x64"),
    (Join-Path $Root "_internal"),
    $Root
  )
  foreach ($dir in $candidates) {
    $exe = Find-LlamaExeIn -DirPath $dir
    if ($exe) {
      Write-Host "[start] llama-server.exe found: $exe" -ForegroundColor Cyan
      return $exe
    }
  }
  $tried = ($candidates | ForEach-Object { "- $_" }) -join "`n"
  Write-Host "[start] llama-server.exe not found in any expected location." -ForegroundColor Red
  Write-Host "Tried:`n$tried" -ForegroundColor Red
  Write-Host "Hint: $Root\\_internal\\llama-b7342-bin-win-cuda-12.4-x64\\llama-server.exe" -ForegroundColor Yellow
  return $null
}

function Test-GpuAvailable {
  if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    try {
      $out = & nvidia-smi -L 2>$null
      if ($LASTEXITCODE -eq 0 -and $out -match "GPU") { return $true }
    } catch {
      return $false
    }
  }
  return $false
}

# Resolve base model/mmproj with flexible layout (supports _internal).
function Find-GgufIn {
  param(
    [string]$DirPath,
    [string[]]$Names,
    [string]$Regex
  )
  if ([string]::IsNullOrWhiteSpace($DirPath)) { return $null }
  if (-not (Test-Path $DirPath)) { return $null }
  $item = Get-Item -LiteralPath $DirPath -ErrorAction SilentlyContinue
  if ($item -and -not $item.PSIsContainer) {
    if (($Names -contains $item.Name) -or ($Regex -and ($item.Name -match $Regex))) {
      return $item.FullName
    }
    return $null
  }
  foreach ($name in $Names) {
    $direct = Join-Path $DirPath $name
    if (Test-Path $direct) { return $direct }
  }
  try {
    $hit = Get-ChildItem -Path $DirPath -Recurse -Filter "*.gguf" -ErrorAction SilentlyContinue |
      Where-Object { ($Names -contains $_.Name) -or ($Regex -and ($_.Name -match $Regex)) } |
      Select-Object -First 1
    if ($hit) { return $hit.FullName }
  } catch {
    return $null
  }
  return $null
}

function Resolve-BaseModel {
  param([string]$Root)
  if (-not [string]::IsNullOrWhiteSpace($env:LLAMA_MODEL_PATH)) {
    if (Test-Path $env:LLAMA_MODEL_PATH) { return $env:LLAMA_MODEL_PATH }
    Write-Host "[start] LLAMA_MODEL_PATH not found: $($env:LLAMA_MODEL_PATH)" -ForegroundColor Yellow
  }
  $appId = if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_APP_ID)) { "edge_agent" } else { $env:EDGE_AGENT_APP_ID }
  $appDataRoot = $env:LOCALAPPDATA
  $appModelsRoot = if ([string]::IsNullOrWhiteSpace($appDataRoot)) { $null } else { Join-Path $appDataRoot $appId }
  $envModelsRoot = $env:EDGE_AGENT_MODELS_DIR
  if (-not [string]::IsNullOrWhiteSpace($envModelsRoot) -and -not [System.IO.Path]::IsPathRooted($envModelsRoot)) {
    $envModelsRoot = Join-Path $Root $envModelsRoot
  }
  $rootParent = Split-Path -Parent $Root
  $rootGrand = Split-Path -Parent $rootParent
  $names = @("Qwen3VL-4B-Instruct-Q8_0.gguf")
  $regex = "Qwen3VL-4B-Instruct.*\\.gguf$"
  $candidates = @(
    (if ($envModelsRoot) { Join-Path $envModelsRoot "Qwen3-VL-4B-Instruct" }),
    (if ($envModelsRoot) { $envModelsRoot }),
    (if ($appModelsRoot) { Join-Path $appModelsRoot "models\\Qwen3-VL-4B-Instruct" }),
    (if ($appModelsRoot) { Join-Path $appModelsRoot "models" }),
    (Join-Path $Root "models\\Qwen3-VL-4B-Instruct"),
    (Join-Path $Root "_internal\\models\\Qwen3-VL-4B-Instruct"),
    (Join-Path $Root "dist\\edge_agent\\_internal\\models\\Qwen3-VL-4B-Instruct"),
    (Join-Path $rootParent "models\\Qwen3-VL-4B-Instruct"),
    (Join-Path $rootGrand "models\\Qwen3-VL-4B-Instruct"),
    (Join-Path $Root "models"),
    (Join-Path $Root "_internal\\models"),
    (Join-Path $Root "dist\\edge_agent\\_internal\\models"),
    (Join-Path $rootParent "models"),
    (Join-Path $rootGrand "models"),
    (Join-Path $Root "_internal"),
    $Root
  )
  foreach ($dir in $candidates) {
    $hit = Find-GgufIn -DirPath $dir -Names $names -Regex $regex
    if ($hit) {
      Write-Host "[start] base model found: $hit" -ForegroundColor Cyan
      return $hit
    }
  }
  $tried = ($candidates | ForEach-Object { "- $_" }) -join "`n"
  Write-Host "[start] base model gguf not found. Set LLAMA_MODEL_PATH." -ForegroundColor Red
  Write-Host "Tried:`n$tried" -ForegroundColor Red
  Write-Host "Hint: $Root\\models\\Qwen3-VL-4B-Instruct\\Qwen3VL-4B-Instruct-Q8_0.gguf" -ForegroundColor Yellow
  return $null
}

function Resolve-Mmproj {
  param([string]$Root)
  if (-not [string]::IsNullOrWhiteSpace($env:LLAMA_MMPROJ_PATH)) {
    if (Test-Path $env:LLAMA_MMPROJ_PATH) { return $env:LLAMA_MMPROJ_PATH }
    Write-Host "[start] LLAMA_MMPROJ_PATH not found: $($env:LLAMA_MMPROJ_PATH)" -ForegroundColor Yellow
  }
  $appId = if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_APP_ID)) { "edge_agent" } else { $env:EDGE_AGENT_APP_ID }
  $appDataRoot = $env:LOCALAPPDATA
  $appModelsRoot = if ([string]::IsNullOrWhiteSpace($appDataRoot)) { $null } else { Join-Path $appDataRoot $appId }
  $envModelsRoot = $env:EDGE_AGENT_MODELS_DIR
  if (-not [string]::IsNullOrWhiteSpace($envModelsRoot) -and -not [System.IO.Path]::IsPathRooted($envModelsRoot)) {
    $envModelsRoot = Join-Path $Root $envModelsRoot
  }
  $rootParent = Split-Path -Parent $Root
  $rootGrand = Split-Path -Parent $rootParent
  $names = @("mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf")
  $regex = "^mmproj-.*Qwen3VL-4B-Instruct.*\\.gguf$"
  $candidates = @(
    (if ($envModelsRoot) { Join-Path $envModelsRoot "Qwen3-VL-4B-Instruct" }),
    (if ($envModelsRoot) { $envModelsRoot }),
    (if ($appModelsRoot) { Join-Path $appModelsRoot "models\\Qwen3-VL-4B-Instruct" }),
    (if ($appModelsRoot) { Join-Path $appModelsRoot "models" }),
    (Join-Path $Root "models\\Qwen3-VL-4B-Instruct"),
    (Join-Path $Root "_internal\\models\\Qwen3-VL-4B-Instruct"),
    (Join-Path $Root "dist\\edge_agent\\_internal\\models\\Qwen3-VL-4B-Instruct"),
    (Join-Path $rootParent "models\\Qwen3-VL-4B-Instruct"),
    (Join-Path $rootGrand "models\\Qwen3-VL-4B-Instruct"),
    (Join-Path $Root "models"),
    (Join-Path $Root "_internal\\models"),
    (Join-Path $Root "dist\\edge_agent\\_internal\\models"),
    (Join-Path $rootParent "models"),
    (Join-Path $rootGrand "models"),
    (Join-Path $Root "_internal"),
    $Root
  )
  foreach ($dir in $candidates) {
    $hit = Find-GgufIn -DirPath $dir -Names $names -Regex $regex
    if ($hit) {
      Write-Host "[start] mmproj found: $hit" -ForegroundColor Cyan
      return $hit
    }
  }
  $tried = ($candidates | ForEach-Object { "- $_" }) -join "`n"
  Write-Host "[start] mmproj not found. Set LLAMA_MMPROJ_PATH." -ForegroundColor Red
  Write-Host "Tried:`n$tried" -ForegroundColor Red
  Write-Host "Hint: $Root\\models\\Qwen3-VL-4B-Instruct\\mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf" -ForegroundColor Yellow
  return $null
}

function Resolve-EmbedModel {
  param([string]$Root)
  if (-not [string]::IsNullOrWhiteSpace($env:EMBED_MODEL_PATH)) {
    if (Test-Path $env:EMBED_MODEL_PATH) { return $env:EMBED_MODEL_PATH }
    Write-Host "[start] EMBED_MODEL_PATH not found: $($env:EMBED_MODEL_PATH)" -ForegroundColor Yellow
  }
  $appId = if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_APP_ID)) { "edge_agent" } else { $env:EDGE_AGENT_APP_ID }
  $appDataRoot = $env:LOCALAPPDATA
  $appModelsRoot = if ([string]::IsNullOrWhiteSpace($appDataRoot)) { $null } else { Join-Path $appDataRoot $appId }
  $envModelsRoot = $env:EDGE_AGENT_MODELS_DIR
  if (-not [string]::IsNullOrWhiteSpace($envModelsRoot) -and -not [System.IO.Path]::IsPathRooted($envModelsRoot)) {
    $envModelsRoot = Join-Path $Root $envModelsRoot
  }
  $rootParent = Split-Path -Parent $Root
  $rootGrand = Split-Path -Parent $rootParent
  $names = @("bge-small-zh-v1.5-q4_k_m.gguf")
  $regex = "bge-small-zh-v1.5.*\\.gguf$"
  $candidates = @(
    (if ($envModelsRoot) { Join-Path $envModelsRoot "bge-small-zh-v1.5-gguf" }),
    (if ($envModelsRoot) { $envModelsRoot }),
    (if ($appModelsRoot) { Join-Path $appModelsRoot "models\\bge-small-zh-v1.5-gguf" }),
    (if ($appModelsRoot) { Join-Path $appModelsRoot "models" }),
    (Join-Path $Root "models\\bge-small-zh-v1.5-gguf"),
    (Join-Path $Root "_internal\\models\\bge-small-zh-v1.5-gguf"),
    (Join-Path $Root "dist\\edge_agent\\_internal\\models\\bge-small-zh-v1.5-gguf"),
    (Join-Path $rootParent "models\\bge-small-zh-v1.5-gguf"),
    (Join-Path $rootGrand "models\\bge-small-zh-v1.5-gguf"),
    (Join-Path $Root "models"),
    (Join-Path $Root "_internal\\models"),
    (Join-Path $Root "dist\\edge_agent\\_internal\\models"),
    (Join-Path $rootParent "models"),
    (Join-Path $rootGrand "models"),
    (Join-Path $Root "_internal"),
    $Root
  )
  foreach ($dir in $candidates) {
    $hit = Find-GgufIn -DirPath $dir -Names $names -Regex $regex
    if ($hit) {
      Write-Host "[start] embedding model found: $hit" -ForegroundColor Cyan
      return $hit
    }
  }
  $tried = ($candidates | ForEach-Object { "- $_" }) -join "`n"
  Write-Host "[start] embedding model not found. Set EMBED_MODEL_PATH." -ForegroundColor Red
  Write-Host "Tried:`n$tried" -ForegroundColor Red
  Write-Host "Hint: $Root\\models\\bge-small-zh-v1.5-gguf\\bge-small-zh-v1.5-q4_k_m.gguf" -ForegroundColor Yellow
  return $null
}

# Guard against multiple launches by checking expected ports.
$portsToCheck = @(8080, 8081, 8082, 8003)
$busyDetails = @()
foreach ($p in $portsToCheck) {
  try {
    $conn = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $conn) {
      $connPid = $conn.OwningProcess
      $proc = Get-Process -Id $connPid -ErrorAction SilentlyContinue
      if ($proc) {
        $busyDetails += ("{0}({1}:{2})" -f $p, $proc.ProcessName, $connPid)
      } else {
        $busyDetails += ("{0}(pid:{1})" -f $p, $connPid)
      }
    }
  } catch {
    # Ignore lookup failures and continue.
  }
}
if ($busyDetails.Count -gt 0) {
  Write-Host "[start] already running, ports in use: $($busyDetails -join ', ')" -ForegroundColor Yellow
  return
}

$llamaExe = Resolve-LlamaExe -Root $root
if (-not $llamaExe) { return }
$llamaDir = Split-Path -Parent $llamaExe
$pathParts = $env:PATH -split ';'
if ($pathParts -notcontains $llamaDir) {
  $env:PATH = "$llamaDir;$env:PATH"
}
$hasGpu = Test-GpuAvailable
$gpuLayersEnv = $env:LLAMA_N_GPU_LAYERS
if (-not [string]::IsNullOrWhiteSpace($gpuLayersEnv)) {
  $nGpuLayers = $gpuLayersEnv.Trim()
} else {
  $exeLower = $llamaExe.ToLower()
  $hasCudaDll = Test-Path (Join-Path $llamaDir "ggml-cuda.dll")
  $gpuEnabled = ($exeLower -like "*cuda*") -or ($exeLower -like "*win-cuda*") -or $hasCudaDll
  if ($gpuEnabled -and $hasGpu) {
    $nGpuLayers = "36"
  } else {
    if ($hasGpu -and -not $gpuEnabled) {
      Write-Host "[start] GPU detected but CUDA backend not found next to llama-server." -ForegroundColor Yellow
    }
    $nGpuLayers = "0"
  }
}
function Get-LoraRoots {
  param([string]$Root)
  return @(
    (Join-Path $Root "tools\\mount_lora"),
    (Join-Path $Root "_internal\\tools\\mount_lora"),
    (Join-Path $Root "mount_lora"),
    (Join-Path $Root "_internal\\mount_lora")
  )
}

function Resolve-ActiveLoraFile {
  param([string]$Root)
  $envFile = $env:ACTIVE_LORA_FILE
  if (-not [string]::IsNullOrWhiteSpace($envFile)) {
    $envFile = $envFile.Trim()
    if ([System.IO.Path]::IsPathRooted($envFile)) {
      return $envFile
    }
    $rootCandidate = Join-Path $Root $envFile
    if (Test-Path $rootCandidate) { return $rootCandidate }
    $internalCandidate = Join-Path $Root "_internal" $envFile
    return $internalCandidate
  }
  foreach ($dir in (Get-LoraRoots -Root $Root)) {
    $candidate = Join-Path $dir "active_lora.txt"
    if (Test-Path $candidate) { return $candidate }
  }
  $fallback = Join-Path $Root "_internal\\tools\\mount_lora\\active_lora.txt"
  if (-not (Test-Path $fallback)) {
    $fallback = Join-Path $Root "_internal\\mount_lora\\active_lora.txt"
  }
  return $fallback
}

function Resolve-ActiveLora {
  param([string]$Root, [string]$ActiveLoraFile)
  if (-not (Test-Path $ActiveLoraFile)) { return $null }
  $line = Get-Content -Path $ActiveLoraFile -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $line) { return $null }
  $raw = $line.Trim()
  if ([string]::IsNullOrWhiteSpace($raw)) { return $null }
  if (Test-Path $raw) { return $raw }
  $name = [System.IO.Path]::GetFileName($raw)
  foreach ($dir in (Get-LoraRoots -Root $Root)) {
    $candidate = Join-Path $dir "lora_GGUF\\$name"
    if (Test-Path $candidate) { return $candidate }
  }
  return $null
}

$activeLoraFile = Resolve-ActiveLoraFile -Root $root
$activeLora = Resolve-ActiveLora -Root $root -ActiveLoraFile $activeLoraFile
$baseModel = Resolve-BaseModel -Root $root
if (-not $baseModel) { return }
$mmproj = Resolve-Mmproj -Root $root
if (-not $mmproj) { return }
$llamaArgs = @(
  "-m", $baseModel,
  "--mmproj", $mmproj,
  "--host", "0.0.0.0",
  "--port", "8080",
  "--alias", "qwen3-vl-plus",
  "-c", "8192",
  "--n-gpu-layers", $nGpuLayers,
  "--threads", "8",
  "--threads-batch", "8",
  "--batch-size", "512",
  "--ubatch-size", "128",
  "--temp", "0.7",
  "--top-k", "40",
  "--top-p", "0.9",
  "--repeat-penalty", "1.1",
  "-n", "-1",
  "--verbose"
)
Write-Host "[start] base model server: no LoRA (port 8080)" -ForegroundColor Cyan

$loraPort = if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_LORA_PORT)) { "8082" } else { $env:EDGE_AGENT_LORA_PORT }
$loraCtx = if ([string]::IsNullOrWhiteSpace($env:LLM_LORA_CTX)) { "4096" } else { $env:LLM_LORA_CTX }
$loraGpuLayers = if ([string]::IsNullOrWhiteSpace($env:LLAMA_LORA_N_GPU_LAYERS)) { "0" } else { $env:LLAMA_LORA_N_GPU_LAYERS }

$embedModel = Resolve-EmbedModel -Root $root
if (-not $embedModel) { return }
$embServerCtx = if ([string]::IsNullOrWhiteSpace($env:EMB_SERVER_CTX)) {
  (if ([string]::IsNullOrWhiteSpace($env:EMB_CTX)) { "1024" } else { $env:EMB_CTX })
} else { $env:EMB_SERVER_CTX }
$embThreads = if ([string]::IsNullOrWhiteSpace($env:EMB_THREADS)) { "4" } else { $env:EMB_THREADS }
$embBatchSize = if ([string]::IsNullOrWhiteSpace($env:EMB_SERVER_BATCH_SIZE)) { "128" } else { $env:EMB_SERVER_BATCH_SIZE }
$embUBatchSize = if ([string]::IsNullOrWhiteSpace($env:EMB_SERVER_UBATCH_SIZE)) { "32" } else { $env:EMB_SERVER_UBATCH_SIZE }
$embPooling = if ([string]::IsNullOrWhiteSpace($env:EMB_POOLING)) { "mean" } else { $env:EMB_POOLING }
$embedArgs = @(
  "-m", $embedModel,
  "--host", "127.0.0.1",
  "--port", "8081",
  "--alias", "bge-small-zh-v1.5",
  "--embedding",
  "--pooling", $embPooling,
  "-c", $embServerCtx,
  "--n-gpu-layers", "0",
  "--threads", $embThreads,
  "--threads-batch", $embThreads,
  "--batch-size", $embBatchSize,
  "--ubatch-size", $embUBatchSize
)

Write-Host "[start] launching llama-server..." -ForegroundColor Cyan
Start-Process -FilePath $llamaExe -ArgumentList $llamaArgs -WorkingDirectory $llamaDir -WindowStyle Normal

if ($activeLora) {
  $env:LOCAL_LLM_ENDPOINT_LORA = "http://127.0.0.1:$loraPort/v1"
  $env:LOCAL_LLM_MODEL_LORA = "qwen3-vl-plus"
  $loraArgs = @(
    "-m", $baseModel,
    "--mmproj", $mmproj,
    "--host", "0.0.0.0",
    "--port", $loraPort,
    "--alias", "qwen3-vl-plus",
    "-c", $loraCtx,
    "--n-gpu-layers", $loraGpuLayers,
    "--threads", "8",
    "--threads-batch", "8",
    "--batch-size", "256",
    "--ubatch-size", "64",
    "--temp", "0.7",
    "--top-k", "40",
    "--top-p", "0.9",
    "--repeat-penalty", "1.1",
    "-n", "-1",
    "--verbose",
    "--lora", $activeLora
  )
  Write-Host "[start] launching llama-server (lora) on port $loraPort..." -ForegroundColor Cyan
  Start-Process -FilePath $llamaExe -ArgumentList $loraArgs -WorkingDirectory $llamaDir -WindowStyle Normal
} else {
  Remove-Item Env:LOCAL_LLM_ENDPOINT_LORA -ErrorAction SilentlyContinue
  Remove-Item Env:LOCAL_LLM_MODEL_LORA -ErrorAction SilentlyContinue
  Write-Host "[start] no active LoRA, skip lora server." -ForegroundColor Yellow
}

function Acquire-EmbedLock {
  $lockPath = Join-Path ([System.IO.Path]::GetTempPath()) "edge_agent_embed.lock"
  if (Test-Path $lockPath) {
    $pidText = Get-Content -Path $lockPath -ErrorAction SilentlyContinue | Select-Object -First 1
    $pidNum = 0
    if ([int]::TryParse(($pidText -as [string]), [ref]$pidNum)) {
      $proc = Get-Process -Id $pidNum -ErrorAction SilentlyContinue
      if ($proc) {
        return $null
      }
    }
    Remove-Item -Force $lockPath -ErrorAction SilentlyContinue
  }
  try {
    Set-Content -Path $lockPath -Value $PID -Encoding UTF8 -Force
    return $lockPath
  } catch {
    return $null
  }
}

$embedLock = Acquire-EmbedLock
if (-not $embedLock) {
  Write-Host "[start] embedding already running (lock present), skip embedding launch." -ForegroundColor Yellow
} else {
  Write-Host "[start] launching llama-server (embeddings)..." -ForegroundColor Cyan
  Start-Process -FilePath $llamaExe -ArgumentList $embedArgs -WorkingDirectory $llamaDir -WindowStyle Normal
}

$embReady = $false
$probeBody = @{ model = "bge-small-zh-v1.5"; input = @("ping") } | ConvertTo-Json -Depth 4
for ($i = 0; $i -lt 30; $i++) {
  try {
    $resp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8081/v1/embeddings" -ContentType "application/json" -Body $probeBody -TimeoutSec 4
    if ($resp.data -and $resp.data[0].embedding) {
      $embReady = $true
      break
    }
  } catch {
    Start-Sleep -Seconds 1
  }
}
if (-not $embReady) {
  Write-Host "[warn] embedding server not ready yet, continue to start uvicorn." -ForegroundColor Yellow
}

Write-Host "[start] launching uvicorn..." -ForegroundColor Cyan
Set-Location $root
if ([string]::IsNullOrWhiteSpace($env:PYTHONPATH)) {
  $env:PYTHONPATH = $root
} else {
  $env:PYTHONPATH = "$root;$env:PYTHONPATH"
}
if ([string]::IsNullOrWhiteSpace($env:LLM_MAX_CONCURRENCY)) { $env:LLM_MAX_CONCURRENCY = "1" }
if ([string]::IsNullOrWhiteSpace($env:EMB_MAX_CONCURRENCY)) { $env:EMB_MAX_CONCURRENCY = "1" }
if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_EMB_MAX_CONCURRENCY)) { $env:EDGE_AGENT_EMB_MAX_CONCURRENCY = $env:EMB_MAX_CONCURRENCY }
if ([string]::IsNullOrWhiteSpace($env:LLM_QUEUE_TIMEOUT)) { $env:LLM_QUEUE_TIMEOUT = "0" }
if ([string]::IsNullOrWhiteSpace($env:EMB_QUEUE_TIMEOUT)) { $env:EMB_QUEUE_TIMEOUT = "30" }
if ([string]::IsNullOrWhiteSpace($env:EMB_BG_QUEUE_TIMEOUT)) { $env:EMB_BG_QUEUE_TIMEOUT = "0.2" }
if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_EMB_QUEUE_TIMEOUT)) { $env:EDGE_AGENT_EMB_QUEUE_TIMEOUT = $env:EMB_QUEUE_TIMEOUT }
if ([string]::IsNullOrWhiteSpace($env:EDGE_AGENT_EMB_BG_QUEUE_TIMEOUT)) { $env:EDGE_AGENT_EMB_BG_QUEUE_TIMEOUT = $env:EMB_BG_QUEUE_TIMEOUT }
if ([string]::IsNullOrWhiteSpace($env:EMB_BATCH_SIZE)) { $env:EMB_BATCH_SIZE = "4" }
$env:EMB_SERVER_CTX = $embServerCtx
$env:EMB_CTX = $embServerCtx
if ([string]::IsNullOrWhiteSpace($env:EMB_CHUNK_MAX_TOKENS)) { $env:EMB_CHUNK_MAX_TOKENS = "480" }
if ([string]::IsNullOrWhiteSpace($env:EMB_CHUNK_STRIDE_TOKENS)) { $env:EMB_CHUNK_STRIDE_TOKENS = "240" }
$env:CHAT_SNAPSHOT_UNIQUE = "1"
$env:CHAT_SNAPSHOT_DISABLE_LOCK = "0"
$env:CHAT_SNAPSHOT_RETRY = "8"
$env:LLAMA_EMB_ENDPOINT = "http://127.0.0.1:8081/v1"
$env:LLAMA_EMB_MODEL = "bge-small-zh-v1.5"
$env:LOCAL_LLM_ENDPOINT = "http://127.0.0.1:8080/v1"
$env:LOCAL_LLM_MODEL = "qwen3-vl-plus"
$env:EMB_DIM = "512"
$env:AUTO_KUZU_INTERVAL = "90"
python -m uvicorn src.server:app --host 127.0.0.1 --port 8003 --workers 1
