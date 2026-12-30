# Light3D - Windows 11 Setup Script (AMD Radeon RX 6500M / DirectML)
$ErrorActionPreference = "Stop"

Write-Host "=== Light3D Setup (Windows 11 + DirectML) ===" -ForegroundColor Cyan

# Select a compatible Python version with prebuilt Windows wheels (3.11-3.14; prefers 3.12)
$pyCmd = $null
$pyArgs = @()

if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($ver in @("3.12", "3.11", "3.13", "3.14")) {
        $null = & py "-$ver" -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $pyCmd = "py"
            $pyArgs = @("-$ver")
            break
        }
    }
}

if (-not $pyCmd -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $verStr = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
    if ($LASTEXITCODE -eq 0 -and $verStr -match '^3\.(11|12|13|14)$') {
        $pyCmd = "python"
    } else {
        Write-Host "Detected Python $verStr on PATH, which is not supported yet by prebuilt Windows wheels (scikit-image / onnxruntime-directml)." -ForegroundColor Red
    }
}

if (-not $pyCmd) {
    Write-Host ""
    Write-Host "Please install Python 3.12 (recommended) using winget or python.org:" -ForegroundColor Yellow
    Write-Host "  winget install -e --id Python.Python.3.12" -ForegroundColor White
    Write-Host "Or download from https://www.python.org/downloads/windows/" -ForegroundColor White
    Write-Host "Then reopen PowerShell and re-run this script." -ForegroundColor Yellow
    exit 1
}

$selectedVer = & $pyCmd @pyArgs -c "import sys; print(sys.version.split()[0])"
Write-Host "Using Python $selectedVer ($pyCmd $($pyArgs -join ' '))" -ForegroundColor DarkCyan

# Check if an existing .venv uses an incompatible Python version (e.g., 3.15)
if (Test-Path ".venv\Scripts\python.exe") {
    $venvVer = & .\.venv\Scripts\python.exe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
    if ($LASTEXITCODE -ne 0 -or $venvVer -notmatch '^3\.(11|12|13|14)$') {
        Write-Host "Removing incompatible .venv (Python $venvVer)..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force ".venv"
    }
}

if (-not (Test-Path ".venv")) {
    Write-Host "[1/3] Creating virtual environment (.venv)..." -ForegroundColor Yellow
    & $pyCmd @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to create virtual environment."
        exit 1
    }
}

Write-Host "[2/3] Upgrading pip and installing lightweight dependencies + DirectML..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to upgrade pip."
    exit 1
}

.\.venv\Scripts\python.exe -m pip install -r requirements-windows-amd.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Error "Dependency installation failed (exit code $LASTEXITCODE). See output above."
    exit 1
}

Write-Host "[3/3] Checking ONNX Runtime execution providers..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe -c "import onnxruntime as ort; print('Providers:', ort.get_available_providers())"
if ($LASTEXITCODE -ne 0) {
    Write-Error "ONNX Runtime import check failed."
    exit 1
}

Write-Host ""
Write-Host "Setup complete! Double-click scripts\run_light3d.bat or run:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe desktop.py" -ForegroundColor White
Write-Host ""
Write-Host "Tip for RX 6500M (4GB VRAM): Set python.exe to 'High performance' in Windows Settings > System > Display > Graphics." -ForegroundColor DarkGray
