@echo off
rem Launch the prediction GUI. Looks for .venv next to the repository, then on the Desktop.
set "PY=%~dp0..\..\..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\Desktop\Hackathon\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
cd /d "%~dp0..\.."
"%PY%" -m methods.learned.predict_gui
if errorlevel 1 pause
