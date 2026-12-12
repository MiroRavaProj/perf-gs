@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
if not exist ".venv\Scripts\pythonw.exe" (
    echo Aertak is not installed in this folder: .venv is missing.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m aertak.start
