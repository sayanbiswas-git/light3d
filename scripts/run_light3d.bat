@echo off
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (
    echo [Light3D] Virtual environment not found. Running setup_windows.ps1...
    powershell -ExecutionPolicy Bypass -File "scripts\setup_windows.ps1"
)
echo [Light3D] Starting desktop studio...
start "" ".venv\Scripts\pythonw.exe" desktop.py
if errorlevel 1 (
    ".venv\Scripts\python.exe" desktop.py
)
