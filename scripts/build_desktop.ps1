#Requires -Version 5.1
<#
.SYNOPSIS
    ClipForge single-installer build script for Windows (.msi / NSIS .exe).
#>
$ErrorActionPreference = "Stop"

function Invoke-Checked {
    param([scriptblock]$Cmd)
    & $Cmd
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE"
    }
}

$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

$TargetTriple = if ($env:TARGET_TRIPLE) { $env:TARGET_TRIPLE } else { "x86_64-pc-windows-msvc" }
$BinDir = Join-Path $RootDir "src-tauri\binaries"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

Write-Host "==> [1/4] Building React + TypeScript frontend..."
Invoke-Checked { npm install }
Invoke-Checked { npm run build }

Write-Host "==> [2/4] Packaging Python FastAPI sidecar (--onedir) for $TargetTriple..."
$VenvDir = Join-Path $RootDir ".build-venv"
Invoke-Checked { python -m venv $VenvDir }
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$VenvPyInstaller = Join-Path $VenvDir "Scripts\pyinstaller.exe"
Invoke-Checked { & $VenvPy -m pip install --upgrade pip pyinstaller }
Invoke-Checked { & $VenvPy -m pip install -r backend\requirements.txt }
Invoke-Checked { & $VenvPyInstaller --clean --noconfirm backend\clipforge-backend.spec }

$SidecarDist = Join-Path $RootDir "dist\clipforge-backend"
$RuntimeDest = Join-Path $BinDir "clipforge-backend-runtime"
if (Test-Path $RuntimeDest) { Remove-Item -Recurse -Force $RuntimeDest }
Copy-Item -Recurse -Force $SidecarDist $RuntimeDest
Copy-Item -Force (Join-Path $RuntimeDest "clipforge-backend.exe") (Join-Path $BinDir "clipforge-backend-$TargetTriple.exe")

Write-Host "==> [3/4] Staging static ffmpeg.exe, ffprobe.exe, and yt-dlp.exe..."
$YtDlpDest = Join-Path $BinDir "yt-dlp-$TargetTriple.exe"
if (-not (Test-Path $YtDlpDest)) {
    Invoke-WebRequest -Uri "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe" -OutFile $YtDlpDest
}

$FfmpegDest = Join-Path $BinDir "ffmpeg-$TargetTriple.exe"
$FfprobeDest = Join-Path $BinDir "ffprobe-$TargetTriple.exe"
if (-not (Test-Path $FfmpegDest) -or -not (Test-Path $FfprobeDest)) {
    $FfmpegZip = Join-Path $env:TEMP "ffmpeg-release-essentials.zip"
    $FfmpegExtract = Join-Path $env:TEMP "ffmpeg-extract"
    Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $FfmpegZip
    if (Test-Path $FfmpegExtract) { Remove-Item -Recurse -Force $FfmpegExtract }
    Expand-Archive -Path $FfmpegZip -DestinationPath $FfmpegExtract
    $FfmpegSrc = Get-ChildItem -Path $FfmpegExtract -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1
    $FfprobeSrc = Get-ChildItem -Path $FfmpegExtract -Recurse -Filter "ffprobe.exe" | Select-Object -First 1
    Copy-Item -Force $FfmpegSrc.FullName $FfmpegDest
    Copy-Item -Force $FfprobeSrc.FullName $FfprobeDest
}

Write-Host "==> [4/4] Building Tauri 2 single installer (.msi / .exe)..."
Invoke-Checked { npx tauri build }

Write-Host "==> Done! Installers are in src-tauri\target\release\bundle\"
