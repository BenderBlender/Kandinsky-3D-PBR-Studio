@echo off
chcp 65001 >nul
setlocal
set "TEMP=M:\Neyrosety\Kandinsky3D-geo\work\funes\tmp"
set "TMP=M:\Neyrosety\Kandinsky3D-geo\work\funes\tmp"
set "TMPDIR=M:\Neyrosety\Kandinsky3D-geo\work\funes\tmp"
set "SCRIPT=%~dp0tools\funes_pro.py"
set "PYEXE=C:\Python310\python.exe"

if "%~1"=="" (
    echo Поиск по локальной памяти проекта Kandinsky3D-geo ^(Funes-Pro^)
    set /p "QUERY=Введите запрос: "
    if not defined QUERY exit /b 0
    call "%PYEXE%" -B -X utf8 "%SCRIPT%" recall "%QUERY%"
    echo.
    pause
) else (
    "%PYEXE%" -B -X utf8 "%SCRIPT%" recall %*
)
