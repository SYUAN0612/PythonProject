@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto check
if not exist "..\build_progress_album\.venv\Scripts\python.exe" goto install
fc /b "requirements.txt" "..\build_progress_album\.venv\installed.txt" >nul 2>&1
if errorlevel 1 goto install
set "MPLCONFIGDIR=%~dp0.mpl-cache"
"..\build_progress_album\.venv\Scripts\python.exe" -B main.py %*
if errorlevel 1 goto failed
exit /b 0
:install
py -3.12 -c "import tkinter" >nul 2>&1
if not errorlevel 1 (
    py -3.12 -m venv .venv
) else (
    python -c "import sys,tkinter;sys.exit(sys.version_info[:2] != (3,12))" >nul 2>&1
    if errorlevel 1 (
        echo Install Python 3.12 x64 with Tkinter and try again.
        goto failed
    )
    python -m venv .venv
)
if errorlevel 1 goto failed
:check
fc /b "requirements.txt" ".venv\installed.txt" >nul 2>&1
if not errorlevel 1 goto run
echo Installing packages in the project environment...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
copy /y "requirements.txt" ".venv\installed.txt" >nul
:run
if not defined MPLCONFIGDIR set "MPLCONFIGDIR=%~dp0.venv\mpl-cache"
".venv\Scripts\python.exe" main.py %*
if not errorlevel 1 exit /b 0
:failed
pause
exit /b 1
