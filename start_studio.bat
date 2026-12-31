@echo off
setlocal EnableExtensions
title Kandinsky3D Studio [http://127.0.0.1:7868]

set "ROOT=%~dp0"
cd /d "%ROOT%"

set "HOST=127.0.0.1"
set "PORT=7868"
set "URL=http://%HOST%:%PORT%"
set "OPEN_BROWSER=1"
set "DETACHED=0"

:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--no-browser" set "OPEN_BROWSER=0"
if /i "%~1"=="--detached" set "DETACHED=1"
if /i "%~1"=="--background" set "DETACHED=1"
shift
goto :parse_args
:args_done

set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] Python virtual environment not found: "%PY%"
    pause
    exit /b 1
)

set "TEMP=%ROOT%.tmp"
set "TMP=%ROOT%.tmp"
set "TMPDIR=%ROOT%.tmp"
set "TORCHINDUCTOR_CACHE_DIR=%ROOT%.tmp\torchinductor"
set "TRITON_CACHE_DIR=%ROOT%.tmp\triton"
set "TORCH_COMPILE_DISABLE=1"
set "PYTHONUTF8=1"

if not exist "%ROOT%.tmp" mkdir "%ROOT%.tmp"
if not exist "%TORCHINDUCTOR_CACHE_DIR%" mkdir "%TORCHINDUCTOR_CACHE_DIR%"
if not exist "%TRITON_CACHE_DIR%" mkdir "%TRITON_CACHE_DIR%"
if exist "%ROOT%.tmp\stop_requested.flag" del /f /q "%ROOT%.tmp\stop_requested.flag" >nul 2>&1

powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%URL%/api/status' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if %ERRORLEVEL% EQU 0 (
    echo [INFO] Kandinsky3D Studio is already running at %URL%
    if "%OPEN_BROWSER%"=="1" start "" "%URL%"
    exit /b 0
)

echo ============================================================
echo  Kandinsky3D Studio - Starting on %URL%
echo  Workspace : %ROOT%
echo  Temp/Cache: %TEMP%
echo  To stop   : run stop_studio.bat or press Ctrl+C
echo ============================================================

if "%DETACHED%"=="1" (
    start "Kandinsky3D Studio Server" /min "%PY%" -u -m uvicorn ui.server:app --host %HOST% --port %PORT%
    powershell -NoProfile -ExecutionPolicy Bypass -Command "for ($i=0; $i -lt 40; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%URL%/api/status' -TimeoutSec 1; if ($r.StatusCode -eq 200) { Write-Host '[OK] Server is ready at %URL%'; exit 0 } } catch {}; Start-Sleep -Milliseconds 500 }; Write-Host '[WARN] Server startup timed out'; exit 1"
    if "%OPEN_BROWSER%"=="1" start "" "%URL%"
    exit /b 0
)

if "%OPEN_BROWSER%"=="1" (
    start "" /b powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -Command "for ($i=0; $i -lt 40; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%URL%/api/status' -TimeoutSec 1; if ($r.StatusCode -eq 200) { Start-Process '%URL%'; break } } catch {}; Start-Sleep -Milliseconds 500 }"
)

"%PY%" -u -m uvicorn ui.server:app --host %HOST% --port %PORT%
set "EXIT_CODE=%ERRORLEVEL%"

if exist "%ROOT%.tmp\stop_requested.flag" (
    del /f /q "%ROOT%.tmp\stop_requested.flag" >nul 2>&1
    exit /b 0
)

if %EXIT_CODE% NEQ 0 (
    echo.
    echo [ERROR] Kandinsky3D Studio exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
