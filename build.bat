@echo off
cd /d "%~dp0"
if "%PYTHON%"=="" set PYTHON=py
if "%WORK%"=="" set WORK=build
"%PYTHON%" -m PyInstaller --noconfirm --clean --onefile --windowed --name midiplayer ^
  --icon "%~dp0midiplayer\assets\icon.ico" ^
  --add-data "%~dp0midiplayer\assets;midiplayer\assets" ^
  --add-data "%~dp0midiplayer\models;midiplayer\models" ^
  --exclude-module tkinter --exclude-module pytest ^
  --workpath "%WORK%" --specpath "%WORK%" --distpath dist midiplayer\__main__.py
