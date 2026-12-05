@echo off
cd /d "%~dp0"
echo [1/3] Creating virtual environment (Python 3.12)...
uv venv --python 3.12 .venv
if errorlevel 1 goto :fail
echo [2/3] Installing dependencies...
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -r requirements-dev.txt
if errorlevel 1 goto :fail
echo [3/3] Done. Run start_gui.bat to launch.
goto :eof
:fail
echo [ERROR] Setup failed. Make sure 'uv' is installed and PyPI is reachable.
pause
exit /b 1
