@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv-model\Scripts\python.exe" (
  echo Please set up the model environment first. See README.md.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:7860/ and select B2 in settings. Press Ctrl+C to stop.
".venv-model\Scripts\python.exe" -m promptcraft app
if errorlevel 1 pause
