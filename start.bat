@echo off
chcp 65001 >nul
echo ============================================
echo   PlantLens 20 类植物智能识别平台 一键启动
echo ============================================
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [1/2] 首次启动：创建 Python 虚拟环境并安装依赖...
  python -m venv .venv
  .venv\Scripts\pip.exe install -r api\requirements.txt
)
echo [2/2] 启动服务，请访问 http://localhost:8000
start "" "http://localhost:8000"
cd api
..\.venv\Scripts\uvicorn.exe main:app --host 0.0.0.0 --port 8000
pause
