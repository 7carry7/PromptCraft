@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\python.exe" (
  echo Please set up the project environment as described in README.md.
  pause
  exit /b 1
)
echo PromptCraft B1 - open http://127.0.0.1:7860/ after startup. Press Ctrl+C to stop.
".venv\python.exe" -m promptcraft app
if errorlevel 1 pause
