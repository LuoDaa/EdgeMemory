param(
  [string]$Name = "edge_agent",
  [switch]$Console,
  [switch]$OneFile,
  [switch]$IncludeModels,
  [switch]$IncludeTorch
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not (Test-Path (Join-Path $root "edge_agent.yaml"))) {
  $root = Split-Path -Parent $root
}
Set-Location $root

$distRoot = Join-Path $root "dist"
$targetDist = Join-Path $distRoot $Name
$buildRoot = Join-Path $root "build"
$specFile = Join-Path $root "$Name.spec"

function Stop-DistProcesses {
  param([string]$DistDir)
  if ([string]::IsNullOrWhiteSpace($DistDir)) { return }
  if (-not (Test-Path $DistDir)) { return }
  $prefix = (Resolve-Path $DistDir).Path.ToLowerInvariant()
  $procs = @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
      $p = $_.Path
      if (-not $p) { return $false }
      try { return $p.ToLowerInvariant().StartsWith($prefix) } catch { return $false }
    })
  if ($procs.Count -gt 0) {
    Write-Host "[build] stopping running processes under dist: $DistDir" -ForegroundColor Yellow
    foreach ($proc in $procs) {
      try {
        Write-Host ("[build] stop pid={0} name={1} path={2}" -f $proc.Id, $proc.ProcessName, $proc.Path) -ForegroundColor Yellow
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
      } catch {
        # ignore
      }
    }
    Start-Sleep -Seconds 1
  }
}

function Remove-DistDirSafe {
  param([string]$Dir)
  if (-not (Test-Path $Dir)) { return }
  Stop-DistProcesses -DistDir $Dir
  try {
    Remove-Item -Recurse -Force $Dir -ErrorAction Stop
  } catch {
    Write-Host "[build] failed to remove $Dir (likely locked). Close any running exe/log viewers and retry." -ForegroundColor Red
    throw
  }
}

function Sync-FrontendGraphAssets {
  param([string]$Root)
  $frontendDir = Join-Path $Root "frontend"
  $staticDir = Join-Path $Root "core\\src\\static"
  if (-not (Test-Path $frontendDir)) { return }
  if (-not (Test-Path $staticDir)) { return }
  $graphHtml = Join-Path $frontendDir "graph.html"
  $graphJs = Join-Path $frontendDir "graph.js"
  if (Test-Path $graphHtml) {
    Copy-Item -Path $graphHtml -Destination (Join-Path $staticDir "graph.html") -Force
  }
  if (Test-Path $graphJs) {
    Copy-Item -Path $graphJs -Destination (Join-Path $staticDir "graph.js") -Force
  }
}

$entry = Join-Path $root "apps\\launcher\\edge_agent_main.py"
if (-not (Test-Path $entry)) {
  Write-Host "[build] entry not found: $entry" -ForegroundColor Red
  exit 1
}

$venvPython = Join-Path $root ".venv\\Scripts\\python.exe"
$pythonCmd = $null
if (Test-Path $venvPython) {
  $pythonCmd = $venvPython
} else {
  $pythonCmd = (Get-Command python -ErrorAction SilentlyContinue).Source
}
if (-not $pythonCmd) {
  Write-Host "[build] python not found. Install Python or create .venv first." -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking pyinstaller..." -ForegroundColor Cyan
& $pythonCmd -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] pyinstaller not found. Install with: pip install pyinstaller" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking PyMuPDF (fitz)..." -ForegroundColor Cyan
& $pythonCmd -c "import fitz" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] PyMuPDF (fitz) not installed. Install with: pip install pymupdf" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking python-pptx..." -ForegroundColor Cyan
& $pythonCmd -c "import pptx" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] python-pptx not installed. Install with: pip install python-pptx" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking python-docx..." -ForegroundColor Cyan
& $pythonCmd -c "import docx" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] python-docx not installed. Install with: pip install python-docx" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking pypdf..." -ForegroundColor Cyan
& $pythonCmd -c "import pypdf" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] pypdf not installed. Install with: pip install pypdf" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking openpyxl..." -ForegroundColor Cyan
& $pythonCmd -c "import openpyxl" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] openpyxl not installed. Install with: pip install openpyxl" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking xlrd..." -ForegroundColor Cyan
& $pythonCmd -c "import xlrd" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] xlrd not installed. Install with: pip install xlrd" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking tifffile..." -ForegroundColor Cyan
& $pythonCmd -c "import tifffile" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] tifffile not installed. Install with: pip install tifffile" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking paddleocr..." -ForegroundColor Cyan
$prevErr = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$env:DISABLE_MODEL_SOURCE_CHECK = "True"
& $pythonCmd -c "import paddleocr" 2>$null | Out-Null
$env:DISABLE_MODEL_SOURCE_CHECK = $null
$ErrorActionPreference = $prevErr
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] paddleocr not installed. Install with: pip install paddleocr" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking paddle..." -ForegroundColor Cyan
$prevErr = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$env:DISABLE_MODEL_SOURCE_CHECK = "True"
& $pythonCmd -c "import paddle" 2>$null | Out-Null
$env:DISABLE_MODEL_SOURCE_CHECK = $null
$ErrorActionPreference = $prevErr
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] paddle not installed. Install with: pip install paddlepaddle" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking pynvml..." -ForegroundColor Cyan
$prevErr = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$env:PYTHONWARNINGS = "ignore::FutureWarning"
& $pythonCmd -W "ignore::FutureWarning" -c "import pynvml" 2>$null | Out-Null
$env:PYTHONWARNINGS = $null
$ErrorActionPreference = $prevErr
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] pynvml not installed. Install with: pip install pynvml" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking json_repair..." -ForegroundColor Cyan
& $pythonCmd -c "import json_repair" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] json_repair not installed. Install with: pip install json-repair" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking langchain_core..." -ForegroundColor Cyan
& $pythonCmd -c "import langchain_core" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] langchain_core not installed. Install with: pip install langchain-core" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking langgraph..." -ForegroundColor Cyan
& $pythonCmd -c "import langgraph" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] langgraph not installed. Install with: pip install langgraph" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking openai (langextract provider)..." -ForegroundColor Cyan
& $pythonCmd -c "import openai" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] openai not installed. Install with: pip install openai" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking uvicorn..." -ForegroundColor Cyan
& $pythonCmd -c "import uvicorn" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] uvicorn not installed. Install with: pip install uvicorn" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking fastapi..." -ForegroundColor Cyan
& $pythonCmd -c "import fastapi" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] fastapi not installed. Install with: pip install fastapi" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking python-multipart..." -ForegroundColor Cyan
& $pythonCmd -c "import multipart" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] python-multipart not installed. Install with: pip install python-multipart" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking starlette..." -ForegroundColor Cyan
& $pythonCmd -c "import starlette" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] starlette not installed. Install with: pip install starlette" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking PySide6 (Qt client)..." -ForegroundColor Cyan
& $pythonCmd -c "import PySide6" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] PySide6 not installed. Install with: pip install PySide6" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking lancedb (vector store)..." -ForegroundColor Cyan
& $pythonCmd -c "import lancedb" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] lancedb not installed. Install with: pip install lancedb" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking pyarrow (lancedb dependency)..." -ForegroundColor Cyan
& $pythonCmd -c "import pyarrow" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] pyarrow not installed. Install with: pip install pyarrow" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking pandas (lancedb dependency)..." -ForegroundColor Cyan
& $pythonCmd -c "import pandas" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] pandas not installed. Install with: pip install pandas" -ForegroundColor Red
  exit 1
}

Write-Host "[build] checking kuzu (graph memory)..." -ForegroundColor Cyan
& $pythonCmd -c "import kuzu" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] kuzu not installed. Install with: pip install kuzu" -ForegroundColor Red
  exit 1
}

Write-Host "[build] syncing frontend graph assets..." -ForegroundColor Cyan
Sync-FrontendGraphAssets -Root $root


$pyinstallerArgs = @(
  $entry,
  "--name", $Name,
  "--noconfirm",
  "--clean"
)
$pyinstallerArgs += @("--paths", $root)
$pyinstallerArgs += @("--paths", (Join-Path $root "apps"))
$pyinstallerArgs += @("--paths", (Join-Path $root "core"))
$memProcRoots = @(
  (Join-Path $root "pipelines\\memory_dataprocess(7)"),
  (Join-Path $root "pipelines\\memory_dataprocess(6)\\memory_dataprocess(5)"),
  (Join-Path $root "pipelines\\memory_dataprocess(4)")
)
foreach ($memProcRoot in $memProcRoots) {
  if (Test-Path $memProcRoot) {
    $pyinstallerArgs += @("--paths", $memProcRoot)
  }
}

if ($OneFile) {
  $pyinstallerArgs += "--onefile"
} else {
  $pyinstallerArgs += "--onedir"
}

if ($Console) {
  $pyinstallerArgs += "--console"
} else {
  $pyinstallerArgs += "--noconsole"
}

# Bundle runtime assets and configs.
$pyinstallerArgs += @("--add-data", "scripts\\start_llama_and_server.ps1;scripts")
if (Test-Path (Join-Path $root "README_test.md")) {
  $pyinstallerArgs += @("--add-data", "README_test.md;.")
}
if (Test-Path (Join-Path $root "README_QT_TEST.md")) {
  $pyinstallerArgs += @("--add-data", "README_QT_TEST.md;.")
}
$pyinstallerArgs += @("--add-data", "core\\src\\static;static")
$pyinstallerArgs += @("--add-data", "core\\src;core\\src")
if (Test-Path (Join-Path $root "edge_agent.yaml")) {
  $pyinstallerArgs += @("--add-data", "edge_agent.yaml;.")
}
if (Test-Path (Join-Path $root "pipelines\\memory_dataprocess(7)")) {
  $pyinstallerArgs += @("--add-data", "pipelines\\memory_dataprocess(7);pipelines\\memory_dataprocess(7)")
}
if (Test-Path (Join-Path $root "pipelines\\memory_dataprocess(6)")) {
  $pyinstallerArgs += @("--add-data", "pipelines\\memory_dataprocess(6);pipelines\\memory_dataprocess(6)")
}
if (Test-Path (Join-Path $root "pipelines\\memory_dataprocess(4)")) {
  $pyinstallerArgs += @("--add-data", "pipelines\\memory_dataprocess(4);pipelines\\memory_dataprocess(4)")
}
if (Test-Path (Join-Path $root "tools\\mount_lora")) {
  $pyinstallerArgs += @("--add-data", "tools\\mount_lora;tools\\mount_lora")
}
if ($IncludeModels) {
  $modelSource = Join-Path $root "models"
  if (-not (Test-Path $modelSource)) {
    $modelSource = Join-Path $root "dist\\edge_agent\\_internal\\models"
  }
  if (Test-Path $modelSource) {
    $pyinstallerArgs += @("--add-data", "$modelSource;models")
  } else {
    Write-Host "[build] models not found, skip bundling models." -ForegroundColor Yellow
  }
}
if (Test-Path (Join-Path $root "llama-b7342-bin-win-cuda-12.4-x64")) {
  $pyinstallerArgs += @("--add-data", "llama-b7342-bin-win-cuda-12.4-x64;llama-b7342-bin-win-cuda-12.4-x64")
}
if (Test-Path (Join-Path $root "TTS")) {
  $ttsApi = Join-Path $root "TTS\\tts_api.py"
  if (Test-Path $ttsApi) {
    $pyinstallerArgs += @("--add-data", "TTS\\tts_api.py;TTS")
  }
  $ttsVoice = Join-Path $root "TTS\\TTS1128.MP3"
  if (Test-Path $ttsVoice) {
    $pyinstallerArgs += @("--add-data", "TTS\\TTS1128.MP3;TTS")
  }
}

# QtWebEngine is optional; collect if available to enable 3D graph view.
$pyinstallerArgs += @("--collect-submodules", "PySide6.QtWebEngineCore")
$pyinstallerArgs += @("--collect-submodules", "PySide6.QtWebEngineWidgets")
$pyinstallerArgs += @("--collect-submodules", "PySide6.QtMultimedia")
$pyinstallerArgs += @("--collect-submodules", "PySide6.QtMultimediaWidgets")

# Ensure local src package resolves before any site-packages "src".
$pyinstallerArgs += @("--hidden-import", "src.llm.local_llm")
$pyinstallerArgs += @("--hidden-import", "src.server")
$pyinstallerArgs += @("--hidden-import", "src.rag.retriever")
$pyinstallerArgs += @("--collect-submodules", "src.rag")
$pyinstallerArgs += @("--collect-submodules", "src.nodes")

# memory_dataprocess modules are imported dynamically via sys.path.
$pyinstallerArgs += @("--hidden-import", "task.upload")
$pyinstallerArgs += @("--hidden-import", "task.tmpclean")
$pyinstallerArgs += @("--hidden-import", "augment.llm_augment")
$pyinstallerArgs += @("--hidden-import", "utils.chat_preprocessor")
$pyinstallerArgs += @("--hidden-import", "utils.word_preprocessor")
$pyinstallerArgs += @("--hidden-import", "utils.imgs_preprocessor")
$pyinstallerArgs += @("--hidden-import", "utils.chat_inf_get")
$pyinstallerArgs += @("--hidden-import", "utils.llm_agent")
$pyinstallerArgs += @("--hidden-import", "utils.llm_agent.vlm")
$pyinstallerArgs += @("--hidden-import", "utils.llm_agent.embedding")
$pyinstallerArgs += @("--hidden-import", "utils.tools")
$pyinstallerArgs += @("--hidden-import", "utils.llm_schedule")

# PyMuPDF is dynamically imported by memory_dataprocess; force include.
$pyinstallerArgs += @("--hidden-import", "fitz")
$pyinstallerArgs += @("--collect-all", "fitz")

# Office parsers are dynamically imported by memory_dataprocess; force include.
$pyinstallerArgs += @("--hidden-import", "pptx")
$pyinstallerArgs += @("--collect-all", "pptx")
$pyinstallerArgs += @("--hidden-import", "docx")
$pyinstallerArgs += @("--collect-all", "docx")
$pyinstallerArgs += @("--hidden-import", "pypdf")
$pyinstallerArgs += @("--collect-all", "pypdf")
$pyinstallerArgs += @("--hidden-import", "openpyxl")
$pyinstallerArgs += @("--collect-all", "openpyxl")
$pyinstallerArgs += @("--hidden-import", "xlrd")
$pyinstallerArgs += @("--collect-all", "xlrd")

# Image/OCR + VLM helpers used by memory_dataprocess.
$pyinstallerArgs += @("--hidden-import", "tifffile")
$pyinstallerArgs += @("--collect-all", "tifffile")
$pyinstallerArgs += @("--hidden-import", "paddleocr")
$pyinstallerArgs += @("--collect-all", "paddleocr")
$pyinstallerArgs += @("--hidden-import", "paddle")
$pyinstallerArgs += @("--collect-all", "paddle")
$pyinstallerArgs += @("--hidden-import", "pynvml")
$pyinstallerArgs += @("--collect-all", "pynvml")
$pyinstallerArgs += @("--hidden-import", "json_repair")
$pyinstallerArgs += @("--collect-all", "json_repair")
$pyinstallerArgs += @("--hidden-import", "langchain_core")
$pyinstallerArgs += @("--collect-all", "langchain_core")
$pyinstallerArgs += @("--hidden-import", "langgraph")
$pyinstallerArgs += @("--collect-all", "langgraph")
$pyinstallerArgs += @("--hidden-import", "openai")
$pyinstallerArgs += @("--collect-all", "openai")
$pyinstallerArgs += @("--hidden-import", "uvicorn")
$pyinstallerArgs += @("--collect-all", "uvicorn")
$pyinstallerArgs += @("--hidden-import", "fastapi")
$pyinstallerArgs += @("--collect-all", "fastapi")
$pyinstallerArgs += @("--hidden-import", "multipart")
$pyinstallerArgs += @("--collect-all", "multipart")
$pyinstallerArgs += @("--hidden-import", "starlette")
$pyinstallerArgs += @("--collect-all", "starlette")

# Kuzu/LanceDB include (both ship native binaries; PyInstaller may miss them without collect-all).
$pyinstallerArgs += @("--hidden-import", "kuzu")
$pyinstallerArgs += @("--collect-all", "kuzu")
$pyinstallerArgs += @("--hidden-import", "lancedb")
$pyinstallerArgs += @("--hidden-import", "lancedb.pydantic")
$pyinstallerArgs += @("--collect-all", "lancedb")
$pyinstallerArgs += @("--hidden-import", "pyarrow")
$pyinstallerArgs += @("--collect-all", "pyarrow")
$pyinstallerArgs += @("--hidden-import", "pandas")
$pyinstallerArgs += @("--collect-all", "pandas")
if (-not $IncludeTorch) {
  Write-Host "[build] torch/transformers stack excluded (use -IncludeTorch to bundle it)." -ForegroundColor Yellow
  $pyinstallerArgs += @("--exclude-module", "torch")
  $pyinstallerArgs += @("--exclude-module", "torchvision")
  $pyinstallerArgs += @("--exclude-module", "torchaudio")
  $pyinstallerArgs += @("--exclude-module", "torchtext")
  $pyinstallerArgs += @("--exclude-module", "torchdata")
  $pyinstallerArgs += @("--exclude-module", "functorch")
  $pyinstallerArgs += @("--exclude-module", "transformers")
  $pyinstallerArgs += @("--exclude-module", "safetensors")
  $pyinstallerArgs += @("--exclude-module", "bitsandbytes")
  $pyinstallerArgs += @("--exclude-module", "accelerate")
  $pyinstallerArgs += @("--exclude-module", "xformers")
  $pyinstallerArgs += @("--exclude-module", "triton")
}

Write-Host "[build] running pyinstaller..." -ForegroundColor Cyan
if (Test-Path $targetDist) {
  Remove-DistDirSafe -Dir $targetDist
}
if (Test-Path $buildRoot) {
  try {
    Remove-Item -Recurse -Force $buildRoot -ErrorAction Stop
  } catch {
    Write-Host "[build] failed to remove build dir $buildRoot (likely locked). Close any running exe/log viewers and retry." -ForegroundColor Red
    throw
  }
}
if (Test-Path $specFile) {
  try {
    Remove-Item -Force $specFile -ErrorAction Stop
  } catch {
    Write-Host "[build] failed to remove spec file $specFile (likely locked). Close any running exe/log viewers and retry." -ForegroundColor Red
    throw
  }
}
& $pythonCmd -m PyInstaller @pyinstallerArgs
if ($LASTEXITCODE -ne 0) {
  Write-Host "[build] pyinstaller failed with exit code $LASTEXITCODE" -ForegroundColor Red
  exit $LASTEXITCODE
}

Write-Host "[build] done: dist\\$Name" -ForegroundColor Green
