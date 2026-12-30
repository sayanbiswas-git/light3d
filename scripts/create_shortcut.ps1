# Light3D - One-Click Desktop Shortcut Creator (Windows 11, pure ASCII)
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$exePath = Join-Path $repoRoot "Light3D.exe"
$batPath = Join-Path $PSScriptRoot "run_light3d.bat"
$desktop = [Environment]::GetFolderPath("Desktop")
$lnkPath = Join-Path $desktop "Light3D.lnk"

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($lnkPath)

if (Test-Path $exePath) {
    $shortcut.TargetPath = $exePath
    $shortcut.WorkingDirectory = $repoRoot
} else {
    $shortcut.TargetPath = $batPath
    $shortcut.WorkingDirectory = $repoRoot
}

$shortcut.Description = "Launch Light3D - Local Image-to-3D Studio"
$shortcut.Save()

Write-Host "Created Desktop shortcut: $lnkPath" -ForegroundColor Green
Write-Host "You can now double-click 'Light3D' on your Desktop anytime!" -ForegroundColor Cyan
