@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3 -m venv .venv || goto fail
)
.venv\Scripts\python -c "import mido, numpy, PySide6" 2>nul || .venv\Scripts\python -m pip install -r requirements.txt || goto fail
start "" .venv\Scripts\pythonw -m midiplayer %*
exit /b 0
:fail
echo Setup failed. Python 3.10 or newer is required: https://www.python.org
pause
exit /b 1
