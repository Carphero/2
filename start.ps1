# VeriSight AI · 图像伪造检测平台 (v1) Windows PowerShell 一键启动脚本
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$PythonCandidates = @(
    "$PSScriptRoot\.venv\Scripts\python.exe",
    "D:\anaconda\envs\music-extender\python.exe",
    "python"
)

$PythonExe = $null
foreach ($cand in $PythonCandidates) {
    if ($cand -eq "python" -or (Test-Path $cand)) {
        $PythonExe = $cand
        break
    }
}

$Port = if ($env:PORT) { $env:PORT } else { "8000" }
Write-Host "========================================================" -ForegroundColor Magenta
Write-Host "  VeriSight AI · 图像伪造检测平台 (v1) 启动中" -ForegroundColor White
Write-Host "  Python : $PythonExe" -ForegroundColor Gray
Write-Host "  Web UI : http://127.0.0.1:$Port" -ForegroundColor Cyan
Write-Host "  API Doc: http://127.0.0.1:$Port/docs" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Magenta

& $PythonExe -m uvicorn app:app --host 0.0.0.0 --port $Port
