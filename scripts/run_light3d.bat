@echo off
title Light3D
cd /d "%~dp0\.."

REM If running inside a prebuilt Light3D.exe folder, launch it directly
if exist "Light3D.exe" (
    start "" "Light3D.exe"
    exit /b 0
)

REM Otherwise launch from source .venv (creating it once if missing)
if not exist ".venv\Scripts\python.exe" (
    echo [Light3D] First-time setup...
    powershell -ExecutionPolicy Bypass -File "scripts\setup_windows.ps1"
    if errorlevel 1 (
        echo.
        echo [Light3D] Setup failed. Read the message above.
        pause
        exit /b 1
    )
)

REM Prefer pythonw (no console window), fall back to python so errors remain visible
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" desktop.py
) else (
    ".venv\Scripts\python.exe" desktop.py
    if errorlevel 1 pause
)
