@echo off
setlocal
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 pipeline\auto_retrain.py --refresh-all --promote --device auto %*
) else (
  python pipeline\auto_retrain.py --refresh-all --promote --device auto %*
)
endlocal
