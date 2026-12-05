@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Virtual environment not found. Run setup_env.bat first.
  pause
  exit /b 1
)
echo Starting calibration GUI at http://127.0.0.1:5089
".venv\Scripts\python.exe" calib_gui.py
pause
