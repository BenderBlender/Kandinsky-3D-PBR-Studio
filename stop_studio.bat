@echo off
setlocal EnableExtensions
title Kandinsky3D Studio - Stopping...

set "ROOT=%~dp0"
cd /d "%ROOT%"
set "K3D_ROOT=%ROOT%"
set "K3D_PORT=7868"
set "NO_WAIT=0"

:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--no-wait" set "NO_WAIT=1"
if /i "%~1"=="--quiet" set "NO_WAIT=1"
shift
goto :parse_args
:args_done

if not exist "%ROOT%.tmp" mkdir "%ROOT%.tmp"
echo stop> "%ROOT%.tmp\stop_requested.flag"

echo ============================================================
echo  Kandinsky3D Studio - Stopping server and freeing GPU VRAM...
echo ============================================================

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference = 'SilentlyContinue';" ^
  "$root = [IO.Path]::GetFullPath($env:K3D_ROOT).TrimEnd('\');" ^
  "$port = [int]$env:K3D_PORT;" ^
  "try { $null = Invoke-RestMethod -Method Post -Uri ('http://127.0.0.1:' + $port + '/api/worker/stop') -TimeoutSec 4; Write-Host '[OK] Graceful GPU worker stop requested via HTTP API.' } catch {};" ^
  "Start-Sleep -Milliseconds 400;" ^
  "$pids = New-Object 'System.Collections.Generic.HashSet[int]';" ^
  "Get-NetTCPConnection -LocalPort $port -State Listen | ForEach-Object { if ($_.OwningProcess -gt 4) { [void]$pids.Add([int]$_.OwningProcess) } };" ^
  "$allProcs = @(Get-CimInstance Win32_Process);" ^
  "$pat = ('ui\.server|ui\.worker|ui[\\/]server|ui[\\/]worker|--port\s+' + $port);" ^
  "foreach ($pr in $allProcs) {" ^
  "  $n = [string]$pr.Name; $cmd = [string]$pr.CommandLine; $exe = [string]$pr.ExecutablePath;" ^
  "  if ($n -ieq 'python.exe' -and ($cmd -match $pat)) { [void]$pids.Add([int]$pr.ProcessId) }" ^
  "  elseif ($n -ieq 'blender.exe' -and $exe.StartsWith($root, [StringComparison]::OrdinalIgnoreCase)) { [void]$pids.Add([int]$pr.ProcessId) }" ^
  "};" ^
  "foreach ($pr in $allProcs) {" ^
  "  if ($pids.Contains([int]$pr.ParentProcessId) -and ([string]$pr.Name -ieq 'python.exe')) { [void]$pids.Add([int]$pr.ProcessId) }" ^
  "};" ^
  "if ($pids.Count -eq 0) {" ^
  "  Write-Host '[INFO] Kandinsky3D Studio is not running.';" ^
  "  Remove-Item -LiteralPath (Join-Path $root '.tmp\stop_requested.flag') -Force -ErrorAction SilentlyContinue;" ^
  "} else {" ^
  "  foreach ($id in $pids) {" ^
  "    $p = Get-Process -Id $id -ErrorAction SilentlyContinue;" ^
  "    if ($p) { Write-Host ('[STOP] Terminating PID ' + $id + ' (' + $p.ProcessName + ')...'); Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }" ^
  "  };" ^
  "  Start-Sleep -Milliseconds 600;" ^
  "};" ^
  "$still = @(Get-NetTCPConnection -LocalPort $port -State Listen);" ^
  "if ($still.Count -eq 0) { Write-Host ('[OK] Port ' + $port + ' is free.') } else { Write-Host ('[WARN] Port ' + $port + ' is still bound by PID ' + $still[0].OwningProcess) };" ^
  "$smi = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>$null;" ^
  "if ($smi) { Write-Host ('[GPU] Current VRAM usage: ' + $smi.Trim() + ' MiB') }"

if "%NO_WAIT%"=="0" (
    echo.
    timeout /t 3
)
exit /b 0
