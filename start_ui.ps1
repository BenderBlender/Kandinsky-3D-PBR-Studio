$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$TmpRoot = Join-Path $Root '.tmp'
$env:TEMP = $TmpRoot
$env:TMP = $TmpRoot
$env:TMPDIR = $TmpRoot
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $TmpRoot 'torchinductor'
$env:TRITON_CACHE_DIR = Join-Path $TmpRoot 'triton'
$env:TORCH_COMPILE_DISABLE = '1'
$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
New-Item -ItemType Directory -Force $env:TORCHINDUCTOR_CACHE_DIR | Out-Null
New-Item -ItemType Directory -Force $env:TRITON_CACHE_DIR | Out-Null
Start-Process 'http://127.0.0.1:7868'
& (Join-Path $Root '.venv\Scripts\python.exe') -m uvicorn ui.server:app --host 127.0.0.1 --port 7868
