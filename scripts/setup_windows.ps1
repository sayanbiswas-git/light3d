# Light3D — Windows 11 Setup Script (AMD Radeon RX 6500M / DirectML)
$ErrorActionPreference = "Stop"

Write-Host "=== Light3D Setup (Windows 11 + DirectML) ===" -ForegroundColor Cyan

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python 3.10–3.12 is required. Install it from https://www.python.org/downloads/windows/ (check 'Add python.exe to PATH')."
    exit 1
}

if (-not (Test-Path ".venv")) {
    Write-Host "[1/3] Creating virtual environment (.venv)..." -ForegroundColor Yellow
    python -m venv .venv
}

Write-Host "[2/3] Upgrading pip and installing lightweight dependencies + DirectML..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-windows-amd.txt

Write-Host "[3/3] Checking ONNX Runtime execution providers..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe -c "import onnxruntime as ort; print('Providers:', ort.get_available_providers())"

Write-Host ""
Write-Host "Setup complete! Double-click scripts\run_light3d.bat or run:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe desktop.py" -ForegroundColor White
Write-Host ""
Write-Host "Tip for RX 6500M (4GB VRAM): Set python.exe to 'High performance' in Windows Settings > System > Display > Graphics." -ForegroundColor DarkGray
