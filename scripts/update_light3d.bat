@echo off
title Update Light3D
cd /d "%~dp0\.."

echo [Light3D] Downloading latest update from GitHub (keeps .venv, models, and outputs)...
if exist ".git" (
    git pull --ff-only origin main
    if errorlevel 1 (
        echo [Light3D] git pull failed. Falling back to zip update...
        goto :zip_update
    )
    goto :done
)

:zip_update
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $z=Join-Path $env:TEMP 'light3d-main.zip'; $d=Join-Path $env:TEMP 'light3d-extract'; if(Test-Path $d){Remove-Item -Recurse -Force $d}; Invoke-WebRequest -Uri 'https://github.com/sayanbiswas-git/light3d/archive/refs/heads/main.zip' -OutFile $z; Expand-Archive -Path $z -DestinationPath $d -Force; Copy-Item -Path (Join-Path $d 'light3d-main\*') -Destination (Get-Location).Path -Recurse -Force; Remove-Item -Recurse -Force $d,$z"
if errorlevel 1 (
    echo [Light3D] Update failed. Check your internet connection.
    pause
    exit /b 1
)

:done
echo.
echo [Light3D] Updated! Launching Light3D...
call "scripts\run_light3d.bat"
