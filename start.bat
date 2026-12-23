@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

echo ========================================================
echo   VeriSight AI - 图像伪造检测平台 (v1) 一键启动
echo ========================================================

cd /d "%~dp0"

set "PYTHON_EXE="
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "D:\anaconda\envs\music-extender\python.exe" set "PYTHON_EXE=D:\anaconda\envs\music-extender\python.exe"
if not defined PYTHON_EXE set "PYTHON_EXE=python"

echo [INFO] Python: %PYTHON_EXE%
if not defined PORT set "PORT=8000"

echo [INFO] 启动服务：http://127.0.0.1:%PORT%
echo [INFO] API 文档：http://127.0.0.1:%PORT%/docs
echo [INFO] 提示：若 HuggingFace 官方源受限，平台将自动切换至 https://hf-mirror.com 镜像加速
echo.

"%PYTHON_EXE%" -m uvicorn app:app --host 0.0.0.0 --port %PORT%
pause
